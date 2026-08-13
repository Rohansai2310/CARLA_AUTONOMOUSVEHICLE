import carla

try:
    from agents.navigation.global_route_planner import GlobalRoutePlanner
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        "CARLA navigation agents were not found. Set CARLA_ROOT to the "
        "extracted CARLA 0.9.16 directory (or CARLA_PYTHONAPI to its "
        "PythonAPI/carla directory) before running this project."
    ) from error


class RoutePlanner:

    def __init__(self, world, resolution=2.0):

        self.world = world
        self.map = world.get_map()

        self.grp = GlobalRoutePlanner(
            self.map,
            resolution
        )

        self.route = []

    def set_destination(
        self,
        start_location,
        end_location
    ):

        self.route = self.grp.trace_route(
            start_location,
            end_location
        )

        if not self.route:
            raise RuntimeError(
                "CARLA could not generate a route between the selected source "
                "and destination."
            )

        print("=" * 60)
        print(f"Route Generated : {len(self.route)} waypoints")
        print("=" * 60)

    def get_next_waypoint(self, vehicle_location):

        while len(self.route) > 1:

            waypoint = self.route[0][0]

            if waypoint.transform.location.distance(vehicle_location) < 2.5:

                self.route.pop(0)

            else:

                break

        if len(self.route) == 0:

            return None

        return self.route[0][0]

    def route_finished(self):

        return len(self.route) == 0
