import importlib
import math
from pathlib import Path
import sys
import types
import unittest


class Location:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def distance(self, other):
        return math.sqrt(
            (self.x - other.x) ** 2
            + (self.y - other.y) ** 2
            + (self.z - other.z) ** 2
        )


class Rotation:
    pass


class Transform:
    def __init__(self, location=None, rotation=None):
        self.location = location or Location()
        self.rotation = rotation or Rotation()


class Waypoint:
    def __init__(self, transform, road_id=1, lane_id=1):
        self.transform = transform
        self.road_id = road_id
        self.lane_id = lane_id


class FakeMap:
    def __init__(self, spawn_points, snapped=None):
        self.spawn_points = spawn_points
        self.snapped = snapped

    def get_spawn_points(self):
        return self.spawn_points

    def get_waypoint(self, location, **_kwargs):
        transform = self.snapped or Transform(location)
        return Waypoint(transform, road_id=7, lane_id=-1)


carla_stub = types.ModuleType("carla")
carla_stub.Location = Location
carla_stub.Transform = Transform
carla_stub.LaneType = types.SimpleNamespace(Driving=1)
sys.modules.setdefault("carla", carla_stub)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carla"))
route_input = importlib.import_module("route_input")


class RouteInputTests(unittest.TestCase):
    def setUp(self):
        self.points = [
            Transform(Location(0, 0, 0)),
            Transform(Location(25, 0, 0)),
            Transform(Location(50, 10, 0)),
        ]
        self.carla_map = FakeMap(self.points)

    def test_spawn_index_resolves_in_original_map_order(self):
        point = route_input.resolve_route_point("1", self.carla_map, self.points)
        self.assertIs(point.transform, self.points[1])
        self.assertEqual(point.selection_type, "spawn point")

    def test_invalid_spawn_index_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 2"):
            route_input.resolve_route_point("9", self.carla_map, self.points)

    def test_coordinates_are_snapped_to_driving_waypoint(self):
        snapped = Transform(Location(10, 20, 1), Rotation())
        carla_map = FakeMap(self.points, snapped=snapped)
        point = route_input.resolve_route_point("10,20,1", carla_map, self.points)
        self.assertEqual(point.location.x, 10)
        self.assertEqual(point.location.y, 20)
        self.assertEqual(point.location.z, 1.5)

    def test_coordinates_too_far_from_road_are_rejected(self):
        snapped = Transform(Location(100, 100, 0))
        carla_map = FakeMap(self.points, snapped=snapped)
        with self.assertRaisesRegex(ValueError, "nearest driving lane"):
            route_input.resolve_route_point("0,0,0", carla_map, self.points)

    def test_non_interactive_selection_rejects_same_point(self):
        with self.assertRaisesRegex(ValueError, "at least 1 metre apart"):
            route_input.select_route(
                self.carla_map,
                source_arg="1",
                destination_arg="1",
                output_fn=lambda *_args: None,
            )

    def test_non_interactive_selection_returns_route(self):
        selected = route_input.select_route(
            self.carla_map,
            source_arg="0",
            destination_arg="2",
            output_fn=lambda *_args: None,
        )
        self.assertIs(selected.source.transform, self.points[0])
        self.assertIs(selected.destination.transform, self.points[2])

    def test_spawn_point_table_includes_road_lane_and_defaults(self):
        output = []
        route_input.print_spawn_points(
            self.carla_map,
            self.points,
            default_source=0,
            default_destination=2,
            output_fn=output.append,
        )
        table = "\n".join(output)
        self.assertIn("Available source and destination points", table)
        self.assertIn("Road", table)
        self.assertIn("Lane", table)
        self.assertIn("source", table)
        self.assertIn("destination", table)

    def test_interactive_selection_reprompts_after_invalid_input(self):
        answers = iter(["bad", "0", "2", ""])
        output = []
        selected = route_input.select_route(
            self.carla_map,
            default_source=0,
            default_destination=2,
            input_fn=lambda _prompt: next(answers),
            output_fn=output.append,
        )
        self.assertIs(selected.source.transform, self.points[0])
        self.assertIs(selected.destination.transform, self.points[2])
        self.assertTrue(any("Invalid source" in line for line in output))

    def test_spawn_point_table_paginates_large_maps(self):
        points = [Transform(Location(index, 0, 0)) for index in range(21)]
        prompts = []
        route_input.print_spawn_points(
            FakeMap(points),
            points,
            page_size=20,
            paginate=True,
            input_fn=lambda prompt: prompts.append(prompt) or "",
            output_fn=lambda *_args: None,
        )
        self.assertEqual(prompts, ["Press Enter for more points..."])


if __name__ == "__main__":
    unittest.main()
