from enum import Enum
import carla
import config
from perception.obstacle_types import ThreatLevel


class BehaviorState(Enum):
    CRUISE = 0
    JUNCTION = 1
    FOLLOW = 2
    STOP_AT_RED = 3
    STOP = 4
    EMERGENCY = 5
    CAUTION = 6


class BehaviorManager:

    def __init__(self):

        self.state = BehaviorState.CRUISE
        self.debug_counter = 0

    def update(
        self,
        vehicle,
        route,
        traffic_info=None,
        obstacle_assessment=None,
    ):

        """
        Behavior Priority

        EMERGENCY
            ↓
        STOP_AT_RED
            ↓
        FOLLOW
            ↓
        JUNCTION
            ↓
        CRUISE
        """

        if traffic_info is None:
            traffic_info = {}

        # --------------------------------------------------
        # No Route Remaining
        # --------------------------------------------------

        if len(route) == 0:

            self.state = BehaviorState.STOP
            return self.state

        # --------------------------------------------------
        # Read Traffic Information
        # --------------------------------------------------

        traffic_light = traffic_info.get(
            "traffic_light",
            None
        )

        vehicle_ahead = traffic_info.get(
            "vehicle_ahead",
            False
        )

        front_distance = traffic_info.get(
            "front_distance",
            float("inf")
        )

        emergency = traffic_info.get(
            "emergency_vehicle_approaching",
            False
        )

        # --------------------------------------------------
        # Current Waypoint
        # --------------------------------------------------

        world = vehicle.get_world()

        current_location = vehicle.get_location()

        current_wp = world.get_map().get_waypoint(
            current_location
        )

        current_is_junction = current_wp.is_junction

        # --------------------------------------------------
        # Lookahead Junction
        # --------------------------------------------------

        lookahead_is_junction = False

        lookahead = current_wp.next(
            config.JUNCTION_LOOKAHEAD_DISTANCE
        )

        if len(lookahead) > 0:

            lookahead_is_junction = (
                lookahead[0].is_junction
            )

        # --------------------------------------------------
        # Priority Evaluation
        # --------------------------------------------------

        obstacle_level = (
            obstacle_assessment.level
            if obstacle_assessment is not None
            else ThreatLevel.CLEAR
        )

        if emergency or obstacle_level == ThreatLevel.EMERGENCY:

            self.state = BehaviorState.EMERGENCY

        elif traffic_light == carla.TrafficLightState.Red:

            self.state = BehaviorState.STOP_AT_RED

        elif obstacle_level == ThreatLevel.FOLLOW or (
            vehicle_ahead
            and
            front_distance < config.FOLLOW_DISTANCE
        ):

            self.state = BehaviorState.FOLLOW

        elif obstacle_level == ThreatLevel.CAUTION:

            self.state = BehaviorState.CAUTION

        elif (

            current_is_junction

            or

            lookahead_is_junction

        ):

            self.state = BehaviorState.JUNCTION

        else:

            self.state = BehaviorState.CRUISE

        # --------------------------------------------------
        # Debug
        # --------------------------------------------------

        if config.ENABLE_BEHAVIOR_DEBUG:

            self.debug_counter += 1

            if self.debug_counter % 20 == 0:

                print("\n========== Behavior ==========")

                print(
                    f"Current Junction : {current_is_junction}"
                )

                print(
                    f"Lookahead Junction : {lookahead_is_junction}"
                )

                print(
                    f"Vehicle Ahead : {vehicle_ahead}"
                )

                print(
                    f"Front Distance : {front_distance:.2f} m"
                )

                print(
                    f"Traffic Light : {traffic_light}"
                )

                print(
                    f"State : {self.state.name}"
                )

                print("==============================")

        return self.state

    def get_state(self):

        return self.state
