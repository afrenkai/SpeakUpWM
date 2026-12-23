import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor
from torch.distributions import Normal
from SpeakUp.configs.stage_3.stage_3_schema import PolicyRun
from SpeakUp.stage2.models.spatial import in_view


@torch.no_grad()
@jaxtyped(typechecker=beartype)
def sample_turns(
    mean: Float[Tensor, "scene"],  # noqa: F821
    endpoint: Float[Tensor, "scene 2"],
    settings: PolicyRun,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Sample turns and return scores, log probabilities and advantages per scene.

    The returned samples are the Gaussian scores before tanh maps them to angles. If every turn gets the same reward, all advantages are zero.

    @param: mean - Actor's unbounded score per scene. (Tensor)
    @param: endpoint - Target bearing and elevation in degrees. (Tensor)
    @param: settings - Group size, exploration scale and camera limits. (PolicyRun)

    Returns:
        tuple[Tensor, Tensor, Tensor] - Sampled scores, their log probabilities and within-scene
        advantages.
    """
    policy = settings.policy
    distribution = Normal(mean[:, None], policy.exploration_std)
    samples = mean[:, None] + policy.exploration_std * torch.randn(len(mean), policy.group_size, device=mean.device)
    yaw = samples.tanh() * settings.data.training_turn_degrees[1]
    rewards = in_view(yaw, endpoint, settings.data.field_of_view_degrees)
    deviation, average = torch.std_mean(rewards, dim=1, correction=0, keepdim=True)
    # Identical rewards give zero advantage for every turn, even when all turns succeed.
    advantages = (rewards - average) / deviation.clamp_min(1e-6)
    return samples, distribution.log_prob(samples), advantages


@jaxtyped(typechecker=beartype)
def clipped_loss(
    mean: Float[Tensor, "scene"],  # noqa: F821
    samples: Float[Tensor, "scene sample"],
    old_log_probs: Float[Tensor, "scene sample"],
    advantages: Float[Tensor, "scene sample"],
    exploration_std: float,
    clip_ratio: float,
) -> Tensor:
    """
    Compare current and original action probabilities for the sampled turns.

    Clip the probability ratio and use the less favorable objective for each sample. The returned negative
    mean is minimized by the optimizer.

    @param: mean - Current actor score per scene. (Tensor)
    @param: samples - Sampled scores before conversion to angles. (Tensor)
    @param: old_log_probs - Log probabilities under the sampling policy. (Tensor)
    @param: advantages - Relative reward for each sampled turn. (Tensor)
    @param: exploration_std - Standard deviation of the Gaussian score distribution. (float)
    @param: clip_ratio - Maximum deviation from one for the clipped ratio. (float)

    Returns:
        Tensor - Scalar loss averaged over scenes and sampled actions.
    """
    current = Normal(mean[:, None], exploration_std).log_prob(samples)
    ratio = (current - old_log_probs).exp()
    clipped = ratio.clamp(1 - clip_ratio, 1 + clip_ratio)
    return -torch.minimum(ratio * advantages, clipped * advantages).mean()
