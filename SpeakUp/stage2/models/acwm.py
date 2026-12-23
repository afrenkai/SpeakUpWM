"""Adapt attention projections and train the predictor to distinguish alternative turns."""

import torch
from beartype import beartype
from einops import rearrange
from jaxtyping import Float, Int64, jaxtyped
from torch import Tensor, nn
from torch.nn import functional
from SpeakUp.models.speakup import SpeakUp
from SpeakUp.stage2.models.spatial import pairwise_mae


class LowRankProjection(nn.Module):
    """Add a trainable low-rank correction to a frozen projection.

    The correction starts at zero so inserting the adapter preserves the pretrained output.
    """

    def __init__(self, projection: nn.Linear, rank: int) -> None:
        """
        Start with a zero update.

        @param: projection - Frozen linear layer to adapt. (nn.Linear)
        @param: rank - Width of the intermediate low-rank projection. (int)

        Returns:
            None
        """
        super().__init__()
        self.base = projection.requires_grad_(False)
        self.down = nn.Linear(projection.in_features, rank, bias=False)
        self.up = nn.Linear(rank, projection.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, tokens: Tensor) -> Tensor:
        """
        Add the learned correction to the base output.

        @param: tokens - Input features for the frozen and trainable paths. (Tensor)

        Returns:
            Tensor - Base projection plus the learned correction.
        """
        return self.base(tokens) + self.up(self.down(tokens))


class ActionConditionedTraining(SpeakUp):
    """Flow matching with optional turn ranking."""

    turn_steps: int
    ranking_weight: float
    ranking_temperature: float

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        video: Float[Tensor, "batch time patch feature"],
        audio: Float[Tensor, "batch time sound"],
        controls: Float[Tensor, "batch time axis"],
        triplets: Int64[Tensor, "scene 3"],
    ) -> dict[str, Tensor]:
        """
        Add ranking loss for complete triplets.

        @param: video - Normalized patch sequences. (Tensor)
        @param: audio - Normalized audio sequences. (Tensor)
        @param: controls - Per-frame action vectors. (Tensor)
        @param: triplets - Row indices of complete turn groups. (Tensor)

        Returns:
            dict[str, Tensor] - Combined training loss and its reported components.
        """
        outputs = super().forward(video, audio, controls)
        if self.ranking_weight and len(triplets):
            ranking = self.rank_turns(video.float(), audio.float(), controls, triplets)
            outputs["loss"] = outputs["loss"] + self.ranking_weight * ranking
            outputs["ranking_loss"] = ranking.detach()
        return outputs

    def rank_turns(self, video: Tensor, audio: Tensor, controls: Tensor, triplets: Tensor) -> Tensor:
        """
        Score each predicted turn against all three recorded views at the turn endpoint.

        Reuse the opening and initial noise across each triplet. Treat negative patch error as a
        classification score, with the matching branch as the correct class.

        @param: video - Encoded video for all branches. (Tensor)
        @param: audio - Encoded sound for all branches. (Tensor)
        @param: controls - Actions spanning the opening and turn. (Tensor)
        @param: triplets - Row indices of left, hold and right branches. (Tensor)

        Returns:
            Tensor - Scalar cross-entropy loss for matching predicted turns to recorded endpoints.
        """
        boundary = self.context_steps
        openings = triplets[:, 0]
        branches = triplets.flatten()
        shared = openings.repeat_interleave(3)
        # Hold the initial noise fixed across branches so the ranking signal isolates the turn.
        video_noise = torch.randn_like(video[openings, boundary:]).repeat_interleave(3, dim=0)
        audio_noise = torch.randn_like(audio[openings, boundary:]).repeat_interleave(3, dim=0)
        video_velocity = self.predictor(
            video_noise,
            audio_noise,
            video.new_zeros(len(branches)),
            video[shared, :boundary],
            self.mask_context_audio(audio[shared, :boundary]),
            target_controls=controls[branches, boundary:],
            context_controls=controls[shared, :boundary],
        )[0]
        endpoint = self.turn_steps - 1
        predicted = video[shared, boundary - 1] + video_noise[:, endpoint] + video_velocity[:, endpoint].float()
        views = rearrange(predicted, "(scene turn) patch feature -> scene turn patch feature", turn=3)
        scores = -pairwise_mae(views, video[triplets, boundary + endpoint]) / self.ranking_temperature
        labels = torch.arange(3, device=video.device).repeat(len(triplets))
        return functional.cross_entropy(rearrange(scores, "scene turn target -> (scene turn) target"), labels)
