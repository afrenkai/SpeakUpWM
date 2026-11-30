import torch
from torch import Tensor


class WindowBuffer:
    """Shuffle aligned video and audio windows across batches on one worker."""

    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = capacity
        self.generator = torch.Generator().manual_seed(seed)
        self.stored: dict[str, Tensor] = {}

    def exchange(self, windows: dict[str, Tensor], count: int) -> dict[str, Tensor]:
        """Add windows and return up to count windows from the combined buffer.

        During warmup, keep all windows so later batches can sample them again.
        When the stored count reaches capacity, remove each window that this call returns.
        """
        warming = not self.stored or self.stored["video"].shape[0] < self.capacity
        self.stored = (
            windows if not self.stored else {name: torch.cat((self.stored[name], windows[name])) for name in windows}
        )
        order = torch.randperm(self.stored["video"].shape[0], generator=self.generator).to(
            next(iter(windows.values())).device
        )
        output = {name: tensor[order[:count]] for name, tensor in self.stored.items()}
        if not warming:
            self.stored = {name: tensor[order[count:]] for name, tensor in self.stored.items()}
        return output
