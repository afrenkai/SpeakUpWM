import torch
from gram_newton_schulz_ampere import Dion3
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from transformers import get_cosine_with_min_lr_schedule_with_warmup, get_wsd_schedule
from configs.schema import OptimizerConfig
from models.world_model import Block


def build_optimizer(objective: nn.Module, config: OptimizerConfig) -> Optimizer:
    """Optimize only trainable parameters.

    In Dion3 mode, use Dion3 for transformer block matrices and AdamW
    for the remaining trainable parameters.
    """
    trainable = [parameter for parameter in objective.parameters() if parameter.requires_grad]
    matrices = [
        parameter
        for module in objective.modules()
        if isinstance(module, Block)
        for parameter in module.parameters()
        if parameter.ndim == 2 and parameter.requires_grad
    ]
    chosen = {id(parameter) for parameter in matrices}
    remaining = [parameter for parameter in trainable if id(parameter) not in chosen]
    match config.name:
        case "dion3":
            groups = [{"params": matrices, "algorithm": "dion3"}, {"params": remaining, "algorithm": "adamw"}]
            return Dion3(groups, lr=config.learning_rate, weight_decay=config.weight_decay, adjust_lr="rms_norm")
        case "adamw":
            return torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay)


def build_schedule(optimizer: Optimizer, config: OptimizerConfig, total_steps: int) -> LambdaLR:
    match config.schedule:
        case "cosine":
            return get_cosine_with_min_lr_schedule_with_warmup(
                optimizer, config.warmup_steps, total_steps, min_lr_rate=config.final_learning_rate_fraction
            )
        case "wsd":
            return get_wsd_schedule(
                optimizer,
                config.warmup_steps,
                round(config.decay_fraction * total_steps),
                num_training_steps=total_steps,
                min_lr_ratio=config.final_learning_rate_fraction,
            )
