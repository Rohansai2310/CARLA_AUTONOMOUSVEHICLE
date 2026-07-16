"""
adaptive_cruise_control.py

Adaptive Cruise Control (ACC)

Uses radar information to adjust the target speed
so the ego vehicle maintains a safe distance from
the vehicle ahead.
"""


class AdaptiveCruiseControl:

    def __init__(
        self,
        desired_speed=18.0,
        safe_distance=12.0,
        emergency_distance=5.0,
    ):

        self.desired_speed = desired_speed
        self.safe_distance = safe_distance
        self.emergency_distance = emergency_distance

    def update(self, radar_reading):

        """
        radar_reading

        None

        or

        (
            distance,
            relative_velocity
        )

        Returns

        target_speed
        """

      

        if radar_reading is None:

            return self.desired_speed

        distance, relative_velocity = radar_reading

      

        if distance <= self.emergency_distance:

            return 0.0

      

        if distance < self.safe_distance:

            ratio = distance / self.safe_distance

            return self.desired_speed * ratio

    

        return self.desired_speed