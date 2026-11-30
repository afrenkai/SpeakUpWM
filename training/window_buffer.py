import torch
from torch import Tensor


class WindowBuffer:
    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = capacity
        self.generator = torch.Generator().manual_seed(seed)
        self.stored: dict[str, Tensor] = {}

    def exchange(self, windows: dict[str, Tensor], count: int) -> dict[str, Tensor]:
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
