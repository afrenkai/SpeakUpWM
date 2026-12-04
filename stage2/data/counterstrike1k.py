import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn.functional import pad
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize
from configs.loading import load_run_settings
from configs.schema import EncoderConfig, PretrainConfig
from models.encoders import JointEncoder
from stage2.configs.policy import CounterStrikeEvalConfig, GameButton
from stage2.configs.schema import TransitionConfig
from stage2.data.latents import LatentShardWriter, encode_controlled_clip, pack_game_actions


@dataclass(frozen=True)
class TarMember:
    path: str
    offset: int
    size: int


def read_member(origin: str, member: TarMember) -> bytes:
    request = Request(
        f"{origin.rstrip('/')}/{member.path}",
        headers={"Range": f"bytes={member.offset}-{member.offset + member.size - 1}"},
    )
    with urlopen(request, timeout=45) as response:
        if response.status != 206:
            raise ValueError("The server did not honor the byte range.")
        payload = response.read(member.size + 1)
    if len(payload) != member.size:
        raise ValueError("The shard member is truncated.")
    return payload


def aligned_actions(
    rows: NDArray[np.void], start_frame: int, frames: int, fps: float, rate: int, full_buttons: bool = False
) -> Tensor:
    end_frame = start_frame + ceil(frames * fps / rate)
    records = rows[start_frame + 1 : end_frame + 1]
    previous = rows[start_frame:end_frame]
    ends = (np.arange(len(records)) + 1) / fps
    starts = ends - 1 / fps
    edges = np.arange(frames + 1) / rate
    overlap = np.maximum(0.0, np.minimum(edges[1:, None], ends) - np.maximum(edges[:-1, None], starts))
    rotation = np.stack((-records["yaw"], records["pitch"]), axis=1)
    buttons = ((previous["buttons"][:, None] >> np.arange(len(GameButton))) & 1).astype(np.float32)
    return pack_game_actions(
        torch.from_numpy(overlap @ rotation * fps).float(),
        torch.from_numpy(overlap @ buttons * rate).float().clamp(0, 1),
        full_buttons,
    )


def decode_window(media: bytes, start: float, settings: EncoderConfig) -> dict[str, Tensor]:
    rate, frames = settings.video_rate, settings.total_frames
    video = VideoDecoder(media, seek_mode="exact", transforms=[Resize((settings.image_size,) * 2)])
    audio = AudioDecoder(media, sample_rate=settings.sample_rate, num_channels=2)
    pixels = video.get_frames_played_at(seconds=[start + (index + 1) / rate for index in range(frames)]).data
    stereo = audio.get_samples_played_in_range(start_seconds=start, stop_seconds=start + frames / rate).data
    samples = frames * (settings.sample_rate // rate)
    if stereo.shape[0] != 2 or abs(stereo.shape[-1] - samples) > 1:
        raise ValueError("The selected window needs synchronized stereo audio of the expected length.")
    return {"frames": pixels, "waveform": pad(stereo, (0, samples - stereo.shape[-1], 0, 2))}


def member_index(path: Path) -> dict[tuple[str, str], TarMember]:
    table = pd.read_parquet(
        path,
        columns=["sample_key", "member_suffix", "shard_path", "member_offset", "member_length"],
        filters=[("member_suffix", "in", ["actions.bin", "mp4"])],
    )
    return {
        (row.sample_key, row.member_suffix): TarMember(row.shard_path, row.member_offset, row.member_length)
        for row in table.itertuples()
    }


def match_windows(
    rounds: pd.DataFrame,
    members: dict[tuple[str, str], TarMember],
    encoder: EncoderConfig,
    selection: CounterStrikeEvalConfig,
    random: np.random.Generator,
    turn_threshold: float,
    full_buttons: bool,
) -> Iterator[tuple[dict[str, Tensor], Tensor]]:
    action_dtype = np.dtype([("tick", "<u4"), ("pitch", "<f4"), ("yaw", "<f4"), ("buttons", "<u2")])
    for row in rounds.head(selection.rounds_to_try).itertuples():
        fps = float(row.fps)
        horizon = ceil(encoder.total_frames * fps / encoder.video_rate)
        start = int(row.alive_start_frame)
        stop = int(row.alive_end_frame) - horizon
        if stop <= start:
            continue
        raw_actions = read_member(selection.shard_origin, members[row.sample_key, "actions.bin"])
        actions = np.frombuffer(raw_actions, dtype=action_dtype)
        media = None
        for candidate in random.integers(start, stop, size=selection.windows_to_try):
            controls = aligned_actions(
                actions, int(candidate), encoder.total_frames, fps, encoder.video_rate, full_buttons
            )
            future = controls[encoder.context_frames :]
            if (
                float(future[:, :2].abs().sum()) < turn_threshold
                and float(future[:, 2:4].abs().sum()) < 1
                and (not full_buttons or not bool(future[:, 8:].any()))
            ):
                continue
            if media is None:
                media = read_member(selection.shard_origin, members[row.sample_key, "mp4"])
            try:
                clip = decode_window(media, float(candidate) / fps, encoder)
            except (IndexError, RuntimeError, ValueError) as error:
                print(f"Skipped {row.sample_key}: {error}", flush=True)
                continue
            yield clip, controls
            break


def stage(
    metadata: Path,
    index: Path,
    output: Path,
    settings: TransitionConfig,
    selection: CounterStrikeEvalConfig,
    full_buttons: bool = False,
) -> None:
    pretrained = PretrainConfig.from_checkpoint(settings.fit.checkpoint).encoder
    encoder_settings = settings.data.encoder_for_forecast(pretrained)
    encoder = JointEncoder(encoder_settings).cuda().eval()
    device = next(encoder.parameters()).device
    members = member_index(index)
    samples = pd.read_parquet(
        metadata,
        columns=["sample_key", "match_id", "round_id", "map_slug", "alive_start_frame", "alive_end_frame", "fps"],
        filters=[("split", "==", selection.split)],
    )
    if selection.maps:
        samples = samples[samples.map_slug.isin(selection.maps)]
    samples = samples.sample(frac=1, random_state=settings.fit.seed).drop_duplicates("round_id")
    random = np.random.default_rng(settings.fit.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="cs1k-", dir=output.parent) as scratch:
        writer = LatentShardWriter(Path(scratch) / "latents")
        for group, (match, candidates) in enumerate(samples.groupby("match_id")):
            windows = match_windows(
                candidates, members, encoder_settings, selection, random, settings.data.game_hold_degrees, full_buttons
            )
            count = 0
            for count, (clip, controls) in enumerate(islice(windows, selection.clips_per_match), start=1):
                values = encode_controlled_clip(clip, controls, encoder, device)
                writer.append(values | {"group": torch.tensor([[group]])})
            print(f"{candidates.map_slug.iloc[0]} match {group}: {count} windows.", flush=True)
        writer.flush()
        if not writer.written:
            raise ValueError("No test windows met the selection criteria.")
        writer.directory.rename(output)
        print(f"Cached {writer.written} CounterStrike-1K windows.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fit", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--full-gameplay-controls", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    training = TransitionConfig.from_fit(args.fit)
    selection = CounterStrikeEvalConfig.model_validate(load_run_settings(args.config, args.overrides))
    stage(args.metadata, args.index, args.output, training, selection, args.full_gameplay_controls)
