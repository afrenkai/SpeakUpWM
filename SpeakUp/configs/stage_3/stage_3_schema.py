from pathlib import Path
from pydantic import Field, PositiveFloat, PositiveInt
from SpeakUp.configs.stage_2.stage_2_schema import StageTwoConfig
from SpeakUp.models.schema import Schema


class PolicyConfig(Schema):
    """Actor and sampling config"""
    output: Path
    hidden_size: PositiveInt
    history_steps: PositiveInt
    preview_dropout: float = Field(ge=0, le=1)
    learning_rate: PositiveFloat
    batch_size: PositiveInt
    warmup_steps: int = Field(ge=0)
    grpo_steps: PositiveInt
    group_size: int = Field(ge=2)
    exploration_std: PositiveFloat
    clip_ratio: float = Field(gt=0, lt=1)
    updates_per_group: PositiveInt


class PolicyRun(StageTwoConfig):
    """Stage two settings plus the turn policy"""

    policy: PolicyConfig
