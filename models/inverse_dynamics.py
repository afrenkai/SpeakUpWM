import math
import torch
from beartype import beartype
from einops import rearrange, reduce
from jaxtyping import Float, jaxtyped
from torch import Tensor, nn


class InverseDynamicsHead(nn.Module):
    def __init__(self, video_feature: int, patches: int, outputs: int, hidden_dimension: int) -> None:
        super().__init__()
        self.grid = math.isqrt(patches)
        self.columns = nn.Sequential(nn.Linear(3 * video_feature, hidden_dimension), nn.SiLU())
        self.network = nn.Sequential(
            nn.Linear(self.grid * hidden_dimension, hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, outputs),
        )

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        previous: Float[Tensor, "batch time patch feature"],
        current: Float[Tensor, "batch time patch feature"],
    ) -> Float[Tensor, "batch time output"]:
        before = reduce(previous, "batch time (row column) feature -> batch time column feature", "mean", row=self.grid)
        after = reduce(current, "batch time (row column) feature -> batch time column feature", "mean", row=self.grid)
        hidden = self.columns(torch.cat((before, after, after - before), dim=-1))
        return self.network(rearrange(hidden, "batch time column hidden -> batch time (column hidden)"))
