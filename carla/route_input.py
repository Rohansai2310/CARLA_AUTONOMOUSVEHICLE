"""Interactive and command-line source/destination selection for CARLA."""

from __future__ import annotations

from dataclasses import dataclass
import math

import carla


@dataclass(frozen=True)
class RoutePoint:
    transform: object
    selection_type: str
    value: str

    @property
    def location(self):
        return self.transform.location


@dataclass(frozen=True)
class RouteSelection:
    source: RoutePoint
    destination: RoutePoint


def _location_text(location):
    return f"({location.x:.2f}, {location.y:.2f}, {location.z:.2f})"


def _safe_default(default_index, point_count):
    if point_count == 0:
        raise RuntimeError("The current CARLA map has no spawn points.")
    return default_index if 0 <= default_index < point_count else 0


def spawn_point_rows(carla_map, spawn_points):
    """Build display rows without changing the order returned by CARLA."""
    rows = []
    for index, transform in enumerate(spawn_points):
        waypoint = carla_map.get_waypoint(
            transform.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        rows.append(
            (
                index,
                transform.location,
                getattr(waypoint, "road_id", "-"),
                getattr(waypoint, "lane_id", "-"),
            )
        )
    return rows


def print_spawn_points(
    carla_map,
    spawn_points,
    default_source=None,
    default_destination=None,
    page_size=20,
    paginate=False,
    input_fn=input,
    output_fn=print,
):
    rows = spawn_point_rows(carla_map, spawn_points)
    output_fn("\nAvailable source and destination points")
    output_fn(" Index |          X |          Y |       Z | Road | Lane | Default")
    output_fn("-" * 76)

    for offset, (index, location, road_id, lane_id) in enumerate(rows):
        labels = []
        if index == default_source:
            labels.append("source")
        if index == default_destination:
            labels.append("destination")
        output_fn(
            f" {index:5d} | {location.x:10.2f} | {location.y:10.2f} | "
            f"{location.z:7.2f} | {str(road_id):>4} | {str(lane_id):>4} | "
            f"{', '.join(labels)}"
        )
        if paginate and page_size > 0 and (offset + 1) % page_size == 0:
            if offset + 1 < len(rows):
                input_fn("Press Enter for more points...")


def _parse_coordinates(text):
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 3:
        raise ValueError("enter a point index or coordinates in x,y,z format")
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as error:
        raise ValueError("coordinates must be numeric values in x,y,z format") from error
    if not all(math.isfinite(value) for value in values):
        raise ValueError("coordinates must be finite numbers")
    return values


def resolve_route_point(text, carla_map, spawn_points, max_snap_distance=10.0):
    """Resolve a spawn index or x,y,z text into a drivable transform."""
    value = text.strip()
    if value.lstrip("+-").isdigit():
        index = int(value)
        if not 0 <= index < len(spawn_points):
            raise ValueError(f"point index must be between 0 and {len(spawn_points) - 1}")
        return RoutePoint(spawn_points[index], "spawn point", str(index))

    x, y, z = _parse_coordinates(value)
    requested = carla.Location(x=x, y=y, z=z)
    waypoint = carla_map.get_waypoint(
        requested,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if waypoint is None:
        raise ValueError("coordinates could not be projected onto a driving lane")

    snapped = waypoint.transform.location
    distance = requested.distance(snapped)
    if distance > max_snap_distance:
        raise ValueError(
            f"coordinates are {distance:.1f} m from the nearest driving lane "
            f"(maximum {max_snap_distance:.1f} m)"
        )

    transform = carla.Transform(
        carla.Location(x=snapped.x, y=snapped.y, z=snapped.z + 0.5),
        waypoint.transform.rotation,
    )
    return RoutePoint(transform, "custom coordinates", value)


def _points_are_distinct(source, destination, minimum_distance=1.0):
    return source.location.distance(destination.location) >= minimum_distance


def _prompt_point(
    label,
    default_index,
    carla_map,
    spawn_points,
    default_source,
    default_destination,
    input_fn,
    output_fn,
):
    while True:
        print_spawn_points(
            carla_map,
            spawn_points,
            default_source,
            default_destination,
            paginate=True,
            input_fn=input_fn,
            output_fn=output_fn,
        )
        raw = input_fn(
            f"Select {label} [index or x,y,z; Enter={default_index}; list=show again]: "
        ).strip()
        if raw.lower() == "list":
            continue
        if not raw:
            raw = str(default_index)
        try:
            return resolve_route_point(raw, carla_map, spawn_points)
        except ValueError as error:
            output_fn(f"Invalid {label}: {error}")


def select_route(
    carla_map,
    source_arg=None,
    destination_arg=None,
    default_source=0,
    default_destination=0,
    input_fn=input,
    output_fn=print,
):
    spawn_points = carla_map.get_spawn_points()
    default_source = _safe_default(default_source, len(spawn_points))
    default_destination = _safe_default(default_destination, len(spawn_points))

    non_interactive = source_arg is not None and destination_arg is not None
    while True:
        if source_arg is None:
            source = _prompt_point(
                "source", default_source, carla_map, spawn_points,
                default_source, default_destination, input_fn, output_fn,
            )
        else:
            source = resolve_route_point(source_arg, carla_map, spawn_points)

        if destination_arg is None:
            destination = _prompt_point(
                "destination", default_destination, carla_map, spawn_points,
                default_source, default_destination, input_fn, output_fn,
            )
        else:
            destination = resolve_route_point(destination_arg, carla_map, spawn_points)

        if not _points_are_distinct(source, destination):
            message = "source and destination must be at least 1 metre apart"
            if non_interactive:
                raise ValueError(message)
            output_fn(f"Invalid route: {message}")
            source_arg = None
            destination_arg = None
            continue

        distance = source.location.distance(destination.location)
        output_fn("\nRoute selection summary")
        output_fn(
            f" Source:      {_location_text(source.location)} "
            f"[{source.selection_type}: {source.value}]"
        )
        output_fn(
            f" Destination: {_location_text(destination.location)} "
            f"[{destination.selection_type}: {destination.value}]"
        )
        output_fn(f" Direct distance: {distance:.1f} m")

        if non_interactive:
            return RouteSelection(source, destination)
        confirmation = input_fn("Use this route? [Y/n]: ").strip().lower()
        if confirmation in ("", "y", "yes"):
            return RouteSelection(source, destination)
        output_fn("Route selection cancelled. Choose the points again.")

