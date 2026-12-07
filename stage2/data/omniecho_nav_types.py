from enum import Enum
from pathlib import Path
from typing import Literal, NamedTuple, Optional, TypedDict
import numpy as np
from numpy.typing import NDArray

NavAction = Literal["forward", "left", "right", "stop"]
Position = tuple[float, float, float]
Rotation = tuple[float, float, float, float]


class Recording(NamedTuple):
    position: Position
    path: Path


class NavigationEpisode(NamedTuple):
    episode_id: int
    scene: Path
    start: Position
    rotation: Rotation
    goal: Position
    goal_radius: float
    goal_instruction: str
    real_from_world: NDArray[np.float64]
    recordings: tuple[Recording, ...]


class PolicyAction(str, Enum):
    FORWARD = "forward"
    LEFT = "left"
    RIGHT = "right"
    STOP = "stop"


ObservedAction = tuple[PolicyAction, Optional[NDArray[np.uint8]], Optional[NDArray[np.float16]]]


class ReplayStep(NamedTuple):
    rgb: NDArray[np.uint8]
    position: NDArray[np.float32]
    distance_m: float
    action: str


class NavigationOutcome(TypedDict):
    success: bool
    spl: float


class NavigationScore(NavigationOutcome, total=False):
    final_distance_m: float
    path_length_m: float
    expert_path_unavailable: bool


class NavigationTrial(NavigationScore):
    scene: str
    episode: int


class NavigationRunMetrics(TypedDict):
    episodes: int
    scenes: int
    success: float
    spl: float


class NavigationRun(NavigationRunMetrics):
    trials: list[NavigationTrial]


class NavigationEffect(TypedDict):
    episode_weighted_gain: float
    scene_mean_gain: float
    paired_scene_bootstrap_95_percent: list[float]
