"""Shared obstacle-perception types with no CARLA runtime dependency."""

from dataclasses import dataclass, field
from enum import Enum
from math import inf
from typing import Optional


class ThreatLevel(Enum):
    CLEAR = 0
    CAUTION = 1
    FOLLOW = 2
    EMERGENCY = 3


@dataclass(frozen=True)
class RadarDetection:
    distance: float
    relative_velocity: float
    azimuth: float
    altitude: float
    timestamp: float
    sensor: str = "front"
    confidence: float = 1.0

    @property
    def closing_speed(self):
        # CARLA defines positive radar velocity as movement toward the sensor.
        return max(0.0, self.relative_velocity)

    @property
    def time_to_collision(self):
        return self.distance / self.closing_speed if self.closing_speed > 0.05 else inf


@dataclass
class TrackedObstacle:
    track_id: int
    class_name: str = "unknown"
    confidence: float = 0.0
    distance: float = inf
    relative_velocity: float = 0.0
    azimuth: float = 0.0
    sensor: str = "front"
    bbox: Optional[tuple] = None
    first_seen: float = 0.0
    last_seen: float = 0.0
    hits: int = 1
    classification_source: str = "radar"
    scenario_actor_id: Optional[int] = None

    @property
    def closing_speed(self):
        return max(0.0, self.relative_velocity)

    @property
    def time_to_collision(self):
        return self.distance / self.closing_speed if self.closing_speed > 0.05 else inf

    @property
    def stable(self):
        return self.hits >= 3


@dataclass
class ObstacleAssessment:
    level: ThreatLevel = ThreatLevel.CLEAR
    obstacles: list = field(default_factory=list)
    primary: Optional[TrackedObstacle] = None
    safe_distance: float = 0.0
    reason: str = "road clear"
    timestamp: float = 0.0

    @property
    def emergency(self):
        return self.level == ThreatLevel.EMERGENCY
