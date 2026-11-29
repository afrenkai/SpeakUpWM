import torch
from torch import Tensor


class WindowBuffer:
    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = capacity
        self.generator = torch.Generator().manual_seed(seed)
        self.stored: dict[str, Tensor] = {}

    def size(self) -> int:
        return 0 if not self.stored else next(iter(self.stored.values())).shape[0]

    def exchange(self, windows: dict[str, Tensor], count: int) -> dict[str, Tensor]:
        warming = self.size() < self.capacity
        self.stored = (
            windows if not self.stored else {name: torch.cat((self.stored[name], windows[name])) for name in windows}
        )
        order = torch.randperm(self.size(), generator=self.generator).to(next(iter(windows.values())).device)
        output = {name: tensor[order[:count]] for name, tensor in self.stored.items()}
        if not warming:
            self.stored = {name: tensor[order[count:]] for name, tensor in self.stored.items()}
        return output
