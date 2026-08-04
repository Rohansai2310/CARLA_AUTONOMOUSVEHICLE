"""Speed targets from fused obstacle risk, with legacy radar compatibility."""

from perception.obstacle_types import ThreatLevel


class AdaptiveCruiseControl:
    def __init__(self, desired_speed=18.0, safe_distance=12.0, emergency_distance=5.0):
        self.desired_speed = desired_speed
        self.safe_distance = safe_distance
        self.emergency_distance = emergency_distance

    def update(self, obstacle=None, ego_speed_kmh=0.0):
        if obstacle is None:
            return self.desired_speed

        if hasattr(obstacle, "level"):
            assessment = obstacle
            primary = assessment.primary
            if assessment.level == ThreatLevel.EMERGENCY:
                return 0.0
            if assessment.level == ThreatLevel.CAUTION:
                return min(self.desired_speed * 0.6, max(5.0, ego_speed_kmh * 0.8))
            if assessment.level == ThreatLevel.FOLLOW and primary is not None:
                ratio = primary.distance / max(assessment.safe_distance, 0.1)
                closing_penalty = min(primary.closing_speed * 2.0, self.desired_speed)
                return max(0.0, min(self.desired_speed * ratio, self.desired_speed - closing_penalty))
            return self.desired_speed

        # Compatibility for callers still passing (distance, relative_velocity).
        distance, _relative_velocity = obstacle
        if distance <= self.emergency_distance:
            return 0.0
        if distance < self.safe_distance:
            return self.desired_speed * distance / self.safe_distance
        return self.desired_speed
