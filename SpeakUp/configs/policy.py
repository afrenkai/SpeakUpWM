from typing import Literal
from pydantic import Field, PositiveFloat, PositiveInt
from SpeakUp.configs.schema import Schema

type PolicyInput = Literal["observations", "averaged", "forecasts"]
type ActionSelection = Literal["greedy", "softmax", "epsilon_greedy"]


class PolicyConfig(Schema):
    hidden: PositiveInt
    batch_size: PositiveInt
    stream_batch: PositiveInt = 4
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
