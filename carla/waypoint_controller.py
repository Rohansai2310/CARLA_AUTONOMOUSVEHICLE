import math


class PurePursuitController:

    def __init__(
        self,
        wheel_base=2.8,
        lookahead_distance=6.0,
        max_steer=1.0,
    ):

        self.wheel_base = wheel_base
        self.lookahead_distance = lookahead_distance
        self.max_steer = max_steer

    def _closest_index(self, vehicle_location, route):

        closest = 0
        min_distance = float("inf")

        for i, (wp, _) in enumerate(route):

            d = vehicle_location.distance(
                wp.transform.location
            )

            if d < min_distance:
                min_distance = d
                closest = i

        return closest

    def _target_waypoint(self, route, start_index):

        distance = 0.0

        previous = route[start_index][0]

        for i in range(start_index + 1, len(route)):

            current = route[i][0]

            distance += previous.transform.location.distance(
                current.transform.location
            )

            if distance >= self.lookahead_distance:
                return current

            previous = current

        return route[-1][0]

    def run_step(self, vehicle, route):

        if len(route) == 0:
            return 0.0

        transform = vehicle.get_transform()

        location = transform.location

        closest = self._closest_index(
            location,
            route,
        )

        target_wp = self._target_waypoint(
            route,
            closest,
        )

        target = target_wp.transform.location

        dx = target.x - location.x
        dy = target.y - location.y

        yaw = math.radians(
            transform.rotation.yaw
        )

        local_x = (
            math.cos(yaw) * dx +
            math.sin(yaw) * dy
        )

        local_y = (
            -math.sin(yaw) * dx +
            math.cos(yaw) * dy
        )

        if abs(local_x) < 1e-6:
            return 0.0

        curvature = (
            2.0 * local_y
        ) / (
            self.lookahead_distance ** 2
        )

        steer = math.atan(
            self.wheel_base * curvature
        )

        steer /= math.radians(70)

        steer = max(
            -self.max_steer,
            min(self.max_steer, steer)
        )

        return float(steer)