from dataclasses import dataclass
from dataclasses import field

from perception.obstacle_types import ObstacleAssessment


@dataclass
class PerceptionData:

    # Lane

    lane_center: float | None = None

    lane_angle: float = 0.0

    lane_confidence: float = 0.0


    # Obstacle

    vehicle_ahead: bool = False

    front_distance: float = float("inf")

    relative_speed: float = 0.0

    obstacles: list = field(default_factory=list)

    obstacle_assessment: ObstacleAssessment = field(default_factory=ObstacleAssessment)


    # Pedestrian

    pedestrian: bool = False

    pedestrian_distance: float = float("inf")


    # Traffic

    traffic_light = None

    speed_limit: float = 0.0


    # Emergency

    emergency_vehicle: bool = False


    # Misc

    timestamp: float = 0.0
