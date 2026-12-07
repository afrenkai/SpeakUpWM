from enum import StrEnum
from typing import Literal
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt
from configs.schema import Schema

type NavigationBackbone = Literal["speakup", "vjepa21_b"]


class NavigationPolicyConfig(BaseModel):
    seed: int
    visual_features: PositiveInt
    audio_features: PositiveInt
    width: PositiveInt
    layers: PositiveInt
    epochs: PositiveInt
    episode_batch: PositiveInt
    encoding_batch: PositiveInt
    learning_rate: PositiveFloat
    observation_size: PositiveInt
    sample_rate: PositiveInt
    episode_steps: PositiveInt


class NavigationValidation(BaseModel):
    nll: float
    action_accuracy: float


class NavigationTrainingReport(BaseModel):
    backbone: NavigationBackbone
    stereo: bool
    input_dimensions: tuple[PositiveInt, PositiveInt]
    configuration: NavigationPolicyConfig
    train_trajectories: int
    validation_trajectories: int
    train_actions: int
    validation_actions: int
    policy_parameters: int
    best_epoch: int
    validation: list[NavigationValidation]


type PolicyInput = Literal["observations", "averaged", "forecasts"]
type ActionSelection = Literal["greedy", "softmax", "epsilon_greedy"]


class PolicyConfig(Schema):
    hidden: PositiveInt
    batch_size: PositiveInt
    cache_batch: PositiveInt
    steps: PositiveInt
    workers: int = Field(ge=0)
    learning_rate: PositiveFloat
    entropy_weight: PositiveFloat


class PanoramaPolicyConfig(PolicyConfig):
    value_weight: PositiveFloat
    audio_bins: PositiveInt | None = None
    waveform_features: PositiveInt | None = None
    turn_threshold: float = 0.0
    footstep_threshold: float | None = None
    false_turn_threshold: float | None = Field(default=None, ge=0, le=1)
    maximum_turn_degrees: float | None = Field(default=None, gt=0, le=180)
    turn_view_offset_degrees: float = Field(default=0.0, ge=0)


class ReplayPolicyConfig(PolicyConfig):
    epsilon: float = Field(ge=0, le=1)
    temperature: PositiveFloat


type InspectionPolicyConfig = PanoramaPolicyConfig | ReplayPolicyConfig


class GameButton(StrEnum):
    FORWARD = "forward"
    BACK = "back"
    LEFT = "move_left"
    RIGHT = "move_right"
    JUMP = "jump"
    DUCK = "duck"
    WALK = "speed"
    PRIMARY = "attack"
    SECONDARY = "attack2"
    RELOAD = "reload"
    INSPECT = "look_at_weapon"
    USE = "use"


class GameplayPriorConfig(Schema):
    width: PositiveInt
    components: PositiveInt
    epochs: PositiveInt
    batch: PositiveInt
    learning_rate: PositiveFloat
    audio_dropout: float = Field(ge=0, le=1)
    camera_quantile: float = Field(gt=0, lt=1)
    minimum_scale: PositiveFloat
    proposals: PositiveInt


class CounterStrikeEvalConfig(Schema):
    split: Literal["test", "val"]
    maps: tuple[str, ...]
    clips_per_match: PositiveInt
    rounds_to_try: PositiveInt
    windows_to_try: PositiveInt
    shard_origin: str
