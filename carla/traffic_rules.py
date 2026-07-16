import carla
import config


class TrafficRules:

    def __init__(self):
        pass

    # --------------------------------------------------------
    # Traffic Light
    # --------------------------------------------------------

    def get_traffic_light_state(self, vehicle):

        if not vehicle.is_at_traffic_light():
            return None

        traffic_light = vehicle.get_traffic_light()

        if traffic_light is None:
            return None

        return traffic_light.get_state()

    # --------------------------------------------------------
    # Speed Limit
    # --------------------------------------------------------

    def get_speed_limit(self, vehicle):

        return vehicle.get_speed_limit()

    # --------------------------------------------------------
    # Vehicle Ahead (Radar)
    # --------------------------------------------------------

    def get_vehicle_ahead(self, radar_reading):

        if radar_reading is None:
            return False

        distance, _ = radar_reading

        if distance < config.FOLLOW_DISTANCE:
            return True

        return False

    # --------------------------------------------------------
    # Front Distance
    # --------------------------------------------------------

    def get_front_distance(self, radar_reading):

        if radar_reading is None:
            return float("inf")

        distance, _ = radar_reading

        return distance

    # --------------------------------------------------------
    # Emergency Vehicle
    # --------------------------------------------------------

    def emergency_vehicle_detected(self):

        # Future implementation
        return False

    # --------------------------------------------------------
    # Collect Everything
    # --------------------------------------------------------

    def get_traffic_info(
        self,
        vehicle,
        radar_reading=None,
    ):

        return {

            "traffic_light": self.get_traffic_light_state(
                vehicle
            ),

            "speed_limit": self.get_speed_limit(
                vehicle
            ),

            "vehicle_ahead": self.get_vehicle_ahead(
                radar_reading
            ),

            "front_distance": self.get_front_distance(
                radar_reading
            ),

            "emergency_vehicle_approaching": self.emergency_vehicle_detected(),

        }