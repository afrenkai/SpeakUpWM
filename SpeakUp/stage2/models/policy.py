from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor
from torch.nn import functional
from SpeakUp.stage2.configs.policy import ActionSelection


@jaxtyped(typechecker=beartype)
def action_probabilities(
    logits: Float[Tensor, "batch action"], selection: ActionSelection, epsilon: float, temperature: float
) -> Float[Tensor, "batch action"]:
    if selection == "softmax":
        return (logits / temperature).softmax(dim=-1)
    greedy = functional.one_hot(logits.argmax(dim=-1), num_classes=logits.shape[-1]).to(logits)
    if selection == "epsilon_greedy":
        return greedy * (1 - epsilon) + epsilon / logits.shape[-1]
    return greedy
