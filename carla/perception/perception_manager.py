from perception.lane_detector import LaneDetector
from perception.obstacle_detector import ObstacleDetector
from perception.perception_data import PerceptionData


class PerceptionManager:
    def __init__(self, config=None):
        self.lane_detector = LaneDetector(
            show_debug=getattr(config, "ENABLE_OPENCV_VISUALIZATION", False)
        )
        self.obstacle_detector = ObstacleDetector(
            track_timeout=getattr(config, "OBSTACLE_TRACK_TIMEOUT", 0.75),
            emergency_ttc=getattr(config, "EMERGENCY_TTC_SECONDS", 1.5),
            caution_ttc=getattr(config, "CAUTION_TTC_SECONDS", 4.0),
            reaction_time=getattr(config, "REACTION_TIME_SECONDS", 1.0),
            braking_deceleration=getattr(config, "BRAKING_DECELERATION_MPS2", 5.0),
            minimum_gap=getattr(config, "MINIMUM_OBSTACLE_GAP_M", 3.0),
        )

    def update(
        self,
        frame,
        radar_detections,
        traffic_info,
        ego_speed_kmh=0.0,
        timestamp=0.0,
    ):
        perception = PerceptionData()
        lane = self.lane_detector.update(frame)
        perception.lane_center = lane.lane_center
        perception.lane_angle = lane.lane_angle
        perception.lane_confidence = lane.lane_confidence

        assessment = self.obstacle_detector.update(
            radar_detections,
            ego_speed_kmh,
            timestamp,
        )
        perception.obstacles = assessment.obstacles
        perception.obstacle_assessment = assessment
        if assessment.primary is not None:
            perception.vehicle_ahead = True
            perception.front_distance = assessment.primary.distance
            perception.relative_speed = assessment.primary.relative_velocity
        perception.traffic_light = traffic_info.get("traffic_light")
        perception.speed_limit = traffic_info.get("speed_limit", 0.0)
        return perception
