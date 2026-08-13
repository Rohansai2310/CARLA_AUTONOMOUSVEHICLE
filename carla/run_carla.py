"""
run_carla.py

Main entry point for the autonomous driving stack in CARLA 0.9.16.

Loop:
    Camera -> Radar -> Traffic Rules -> Behavior Manager -> Select Controller -> VehicleControl

This file contains no driving logic of its own. It wires the existing
modules together and drives the simulation loop.
"""

import argparse
import os
from pathlib import Path
import sys
import time

import cv2

cv2.setNumThreads(1)

def configure_carla_python_api():
    """Expose CARLA's navigation agents without a machine-specific path."""
    configured_path = os.environ.get("CARLA_PYTHONAPI")
    carla_root = os.environ.get("CARLA_ROOT")

    candidates = []
    if configured_path:
        candidates.append(Path(configured_path).expanduser())
    if carla_root:
        candidates.append(Path(carla_root).expanduser() / "PythonAPI" / "carla")

    for candidate in candidates:
        if candidate.is_dir():
            candidate_string = str(candidate.resolve())
            if candidate_string not in sys.path:
                sys.path.insert(0, candidate_string)
            return

    if candidates:
        checked = ", ".join(str(path) for path in candidates)
        raise SystemExit(
            "CARLA PythonAPI directory not found. Checked: " + checked
        )


configure_carla_python_api()

try:
    import carla
except ModuleNotFoundError as error:
    raise SystemExit(
        "CARLA Python client is not installed. Activate the project virtual "
        "environment and run: python3 -m pip install -r requirements.txt"
    ) from error
from perception.perception_manager import PerceptionManager
from localization.localization import Localization
import config
from vehicle import VehicleManager
from camera import CameraManager, RadarManager, CollisionManager
from controller import Controller
from route_planner import RoutePlanner
from waypoint_controller import PurePursuitController
from behavior_manager import BehaviorManager, BehaviorState
from traffic_rules import TrafficRules
from adaptive_cruise_control import AdaptiveCruiseControl
from steering.vision_controller import VisionController
from steering.steering_fusion import SteeringFusion
from route_input import print_spawn_points, select_route
from safety_metrics import SafetyMetrics
from recording_camera import RecordingCameraManager
from braking_demo import BrakingDemo, BrakingDemoStage


# ==============================================================================
# Helpers
# ==============================================================================
def get_speed_kmh(vehicle):
    """Current vehicle speed in km/h, derived from its velocity vector."""
    velocity = vehicle.get_velocity()
    speed_ms = (velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5
    return speed_ms * 3.6


def apply_control(vehicle, control_dict):
    """Apply a {"steer", "throttle", "brake"} dict to the ego vehicle."""
    vehicle.apply_control(
        carla.VehicleControl(
            steer=float(control_dict["steer"]),
            throttle=float(control_dict["throttle"]),
            brake=float(control_dict["brake"]),
        )
    )


def advance_world(world):
    """Advance CARLA correctly in either synchronous or asynchronous mode."""
    if world.get_settings().synchronous_mode:
        world.tick()
    else:
        world.wait_for_tick()


def route_progress(vehicle, route):
    """Return nearest-route progress and distance to the destination."""
    location = vehicle.get_location()
    closest_index = min(
        range(len(route)),
        key=lambda index: location.distance(route[index][0].transform.location),
    )
    progress = 100.0 * closest_index / max(1, len(route) - 1)
    remaining = location.distance(route[-1][0].transform.location)
    return progress, remaining


def log_demo_status(state, control_dict, speed_kmh, fusion, vehicle, route):
    """One concise status line for the normal route-completion demo."""
    progress, remaining = route_progress(vehicle, route)
    print(
        f"[DRIVE] {progress:5.1f}% | {remaining:6.1f} m remaining | "
        f"{speed_kmh:4.1f} km/h | {state.name:<11} | "
        f"steering={fusion['source']:<12} | "
        f"throttle={control_dict['throttle']:.2f} brake={control_dict['brake']:.2f}"
    )


def draw_obstacle_debug(frame_rgb, perception):
    """Overlay fused obstacle state without modifying the controller's RGB frame."""
    if frame_rgb is None:
        return
    image = cv2.cvtColor(frame_rgb.copy(), cv2.COLOR_RGB2BGR)
    assessment = perception.obstacle_assessment
    for obstacle in assessment.obstacles:
        if obstacle.bbox is None:
            continue
        x1, y1, x2, y2 = (int(value) for value in obstacle.bbox)
        color = (0, 0, 255) if obstacle is assessment.primary else (0, 200, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        ttc = obstacle.time_to_collision
        ttc_text = f"{ttc:.1f}s" if ttc < float("inf") else "inf"
        label = (
            f"#{obstacle.track_id} {obstacle.class_name} "
            f"{obstacle.distance:.1f}m TTC {ttc_text}"
        )
        cv2.putText(image, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    cv2.putText(
        image,
        f"Threat: {assessment.level.name} | {assessment.reason}",
        (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
    )
    cv2.putText(
        image,
        "Radar emergency braking active",
        (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1,
    )
    cv2.imshow("Obstacle Detection", image)
    cv2.waitKey(1)


def draw_route(world, route, life_time=0.0):
    """Draw the full global route as green points for visual verification."""
    for waypoint, _ in route:
        world.debug.draw_point(
            waypoint.transform.location,
            size=0.12,
            color=carla.Color(0, 255, 0),
            life_time=0.0,
            persistent_lines=True
        )


def destination_reached(vehicle, route, threshold_m=5.0):
    """
    True once the ego vehicle is within `threshold_m` of the final waypoint.
    The route is static (PurePursuitController never pops from it), so
    completion is checked against the final waypoint's location directly.
    """
    if len(route) == 0:
        return True

    final_wp = route[-1][0]
    return vehicle.get_location().distance(final_wp.transform.location) < threshold_m


def route_transform_at_distance(route, distance_m, height_offset=0.5):
    """Return a road-aligned transform approximately distance_m along route."""
    if not route:
        return None
    travelled = 0.0
    previous = route[0][0].transform.location
    for waypoint, _road_option in route[1:]:
        location = waypoint.transform.location
        travelled += previous.distance(location)
        if travelled >= distance_m:
            return carla.Transform(
                carla.Location(
                    x=location.x,
                    y=location.y,
                    z=location.z + height_offset,
                ),
                waypoint.transform.rotation,
            )
        previous = location
    return None


# ==============================================================================
# Behavior -> control selection
# ==============================================================================









# ==============================================================================
# Main
# ==============================================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the CARLA autonomous vehicle stack")
    parser.add_argument("--source", help="Source spawn index or CARLA x,y,z coordinates")
    parser.add_argument(
        "--destination", help="Destination spawn index or CARLA x,y,z coordinates"
    )
    parser.add_argument(
        "--list-points",
        action="store_true",
        help="Show all available source/destination spawn points and exit",
    )
    parser.add_argument(
        "--record-video",
        help="Record a 1280x720 third-person MP4 of the autonomous run",
    )
    parser.add_argument(
        "--traffic-count",
        type=int,
        help="Override background traffic count for a repeatable scenario",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="CARLA server host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=2000,
        help="CARLA RPC port (default: 2000)",
    )
    demo_group = parser.add_mutually_exclusive_group()
    demo_group.add_argument(
        "--braking-demo",
        action="store_true",
        help="Record a stopped-lead braking and automatic-resume demonstration",
    )
    demo_group.add_argument(
        "--follow-demo",
        action="store_true",
        help="Stop behind a lead vehicle, resume, and continue to the destination",
    )
    parser.add_argument(
        "--demo-lead-distance",
        type=float,
        default=20.0,
        help="Initial stopped lead-vehicle distance (default: 20 m)",
    )
    parser.add_argument(
        "--demo-stop-duration",
        type=float,
        default=3.0,
        help="Seconds to hold after the ego stops before releasing the lead (default: 3)",
    )
    parser.add_argument(
        "--demo-lead-speed",
        type=float,
        default=15.0,
        help="Lead-vehicle speed after release in km/h (default: 15)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    demo_enabled = args.braking_demo or args.follow_demo
    if args.demo_lead_distance <= 0:
        raise ValueError("--demo-lead-distance must be greater than zero.")
    if args.demo_stop_duration < 0:
        raise ValueError("--demo-stop-duration cannot be negative.")
    if args.demo_lead_speed <= 0:
        raise ValueError("--demo-lead-speed must be greater than zero.")
    vehicle_manager = None
    camera_manager = None
    radar_manager = None
    collision_manager = None
    recording_camera = None
    braking_demo = None
    metrics = SafetyMetrics()

    try:
        # ------------------------------------------------------------
        # Vehicles (VehicleManager owns its own client/world connection)
        # ------------------------------------------------------------
        vehicle_manager = VehicleManager(
            host=args.host,
            port=args.port,
            traffic_manager_port=8000 + (args.port - 2000),
            spawn_index=config.EGO_SPAWN_INDEX,
        )
        spawn_points = vehicle_manager.map.get_spawn_points()
        if args.list_points:
            print_spawn_points(
                vehicle_manager.map,
                spawn_points,
                config.EGO_SPAWN_INDEX,
                config.DESTINATION_INDEX,
            )
            return

        selection = select_route(
            vehicle_manager.map,
            source_arg=args.source,
            destination_arg=args.destination,
            default_source=config.EGO_SPAWN_INDEX,
            default_destination=config.DESTINATION_INDEX,
        )
        vehicle_manager.spawn_transform = selection.source.transform
        ego_vehicle = vehicle_manager.spawn_ego()
        world = vehicle_manager.world

        # ------------------------------------------------------------
        # Sensors
        # ------------------------------------------------------------
        camera_manager = CameraManager(
            ego_vehicle,
            width=config.CAMERA_WIDTH,
            height=config.CAMERA_HEIGHT,
            fov=config.CAMERA_FOV,
            sensor_tick=config.CAMERA_SENSOR_TICK,
        )
        camera_manager.spawn_camera()

        radar_manager = RadarManager(
            ego_vehicle,
            horizontal_fov=config.RADAR_HORIZONTAL_FOV,
            vertical_fov=config.RADAR_VERTICAL_FOV,
            range_m=config.RADAR_RANGE,
            sensor_tick=config.RADAR_SENSOR_TICK,
            points_per_second=config.RADAR_POINTS_PER_SECOND,
        )
        radar_manager.spawn_radar()

        collision_manager = CollisionManager(ego_vehicle)
        collision_manager.spawn_sensor()

        record_path = args.record_video
        if args.braking_demo and not record_path:
            record_path = "outputs/recordings/braking_demo.mp4"
        if record_path:
            recording_camera = RecordingCameraManager(
                ego_vehicle, record_path
            )
            recording_camera.spawn()

        # ------------------------------------------------------------
        # Route: ego's actual spawned location -> configured destination
        # ------------------------------------------------------------
        destination = selection.destination.location

        route_planner = RoutePlanner(world)
        route_planner.set_destination(ego_vehicle.get_location(), destination)
        route = route_planner.route

        traffic_count = 0 if demo_enabled else (
            args.traffic_count
            if args.traffic_count is not None
            else config.TRAFFIC_COUNT
        )
        vehicle_manager.spawn_traffic(
            count=traffic_count,
            minimum_distance=config.TRAFFIC_MIN_DISTANCE_M,
            speed_difference=config.TRAFFIC_SPEED_DIFFERENCE_PERCENT,
            spawn_clearance=config.TRAFFIC_SPAWN_CLEARANCE_M,
        )
        if demo_enabled:
            lead_transform = route_transform_at_distance(
                route, args.demo_lead_distance
            )
            if lead_transform is None:
                raise RuntimeError("Route is too short for the demo lead vehicle.")
            lead = vehicle_manager.spawn_lead_vehicle(
                distance=args.demo_lead_distance,
                autopilot=False,
                transform=lead_transform,
            )
            if lead is None:
                raise RuntimeError("Demo lead vehicle could not be spawned.")
            braking_demo = BrakingDemo(hold_seconds=args.demo_stop_duration)
            mode = "full-route follow demo" if args.follow_demo else "braking demo"
            print(f"[Demo] {mode} ready: lead vehicle is stationary.")
        elif config.SPAWN_LEAD_VEHICLE:
            vehicle_manager.spawn_lead_vehicle(
                distance=config.LEAD_VEHICLE_DISTANCE_M
            )

        draw_route(world, route)

        print("\n=============== AUTONOMOUS ROUTE ===============")
        print(f"Route waypoints : {len(route)}")
        print(f"Destination     : ({destination.x:.1f}, {destination.y:.1f}, {destination.z:.1f})")
        print(f"Target speed    : {config.TARGET_SPEED_KMH:.1f} km/h")
        print("Status          : READY — autonomous driving started")
        print("==================================================\n")

        # ------------------------------------------------------------
        # Controllers / behavior / rules
        # ------------------------------------------------------------
        pure_pursuit = PurePursuitController()
        controller = Controller(target_speed_kmh=config.TARGET_SPEED_KMH)
        vision_controller = VisionController()

        steering_fusion = SteeringFusion(
            smoothing_alpha=config.FUSION_SMOOTHING_ALPHA,
            max_steer_delta=config.FUSION_MAX_STEER_DELTA,
            route_weight=config.FUSION_ROUTE_WEIGHT,
        )
        behavior_manager = BehaviorManager()
        traffic_rules = TrafficRules()
        perception_manager = PerceptionManager(config)
        localization = Localization(ego_vehicle)
        acc = AdaptiveCruiseControl(desired_speed=config.TARGET_SPEED_KMH, safe_distance=config.ACC_DISTANCE)
       
        # ------------------------------------------------------------
        # Wait for first camera frame before entering the control loop
        # ------------------------------------------------------------
        while camera_manager.get_frame() is None:
            advance_world(world)
            localization.update()

        # ------------------------------------------------------------
        # Main control loop
        # ------------------------------------------------------------
        tick_count = 0
        while True:
            advance_world(world)
            tick_count += 1

            if collision_manager.get_last_collision() is not None:
                metrics.record_collision()
                apply_control(ego_vehicle, {"steer": 0.0, "throttle": 0.0, "brake": 1.0})
                print("[run_carla] Collision detected. Vehicle stopped.")
                break

            frame_rgb = camera_manager.get_frame()
            frame_timestamp = camera_manager.get_timestamp()
            radar_detections = radar_manager.get_detections(now=frame_timestamp)
            radar_reading = radar_manager.get_closest_obstacle()
            speed_kmh = get_speed_kmh(ego_vehicle)
            traffic_info = traffic_rules.get_traffic_info(
                ego_vehicle,
                radar_reading,
            )
            perception_started = time.perf_counter()
            perception = perception_manager.update(
                frame_rgb,
                radar_detections,
                traffic_info,
                ego_speed_kmh=speed_kmh,
                timestamp=frame_timestamp,
            )
            metrics.update(
                perception.obstacle_assessment,
                (time.perf_counter() - perception_started) * 1000.0,
            )
            state = behavior_manager.update(
                ego_vehicle,
                route,
                traffic_info,
                perception.obstacle_assessment,
            )

            if braking_demo is not None:
                release_lead = braking_demo.update(
                    frame_timestamp,
                    speed_kmh,
                    perception.obstacle_assessment,
                )
                if release_lead:
                    vehicle_manager.release_lead_vehicle(args.demo_lead_speed)
                if recording_camera is not None:
                    recording_camera.set_status(
                        braking_demo.status(
                            perception.obstacle_assessment, speed_kmh
                        )
                    )

            target_speed = acc.update(perception.obstacle_assessment, speed_kmh)
            if state == BehaviorState.JUNCTION:
                target_speed = max(target_speed, 8.0)
            controller.set_target_speed(target_speed)

            # --------------------------------------------------
            # CNN Steering
            # --------------------------------------------------
            cnn_steer = controller.get_cnn_steering(frame_rgb)

            # --------------------------------------------------
            # Vision Steering
            # --------------------------------------------------
            vision_steer = vision_controller.compute_steering(
                perception.lane_center,
                perception.lane_angle,
                perception.lane_confidence,
                frame_rgb.shape[1],
            )

            # --------------------------------------------------
            # Pure Pursuit Steering
            # --------------------------------------------------
            pp_steer = pure_pursuit.run_step(
                ego_vehicle,
                route,
            )

            # --------------------------------------------------
            # Steering Fusion
            # --------------------------------------------------
            fusion = steering_fusion.fuse(
                cnn_steer,
                vision_steer,
                pp_steer,
                perception.lane_confidence,
                state,
            )

            # --------------------------------------------------
            # PID Speed
            # --------------------------------------------------
            speed = controller.compute_control(
                
                speed_kmh,
                
            )
            # --------------------------------------------------
            # Final Control
            # --------------------------------------------------
            if perception.obstacle_assessment.emergency:
                control_dict = {
                    "steer": 0.0,
                    "throttle": 0.0,
                    "brake": 1.0,
                }
            elif state == BehaviorState.STOP_AT_RED:
                control_dict = {
                    "steer": 0.0,
                    "throttle": 0.0,
                    "brake": 1.0,
                }
            
            elif state in (BehaviorState.STOP, BehaviorState.EMERGENCY):
                control_dict = {
                    "steer": 0.0,
                    "throttle": 0.0,
                    "brake": 1.0,
                }
            
            else:
                control_dict = {
                    "steer": fusion["steer"],
                    "throttle": speed["throttle"],
                    "brake": speed["brake"],
                }

            if config.ENABLE_OPENCV_VISUALIZATION:
                draw_obstacle_debug(frame_rgb, perception)
            
            apply_control(ego_vehicle, control_dict)
            if tick_count % config.DEMO_STATUS_INTERVAL_TICKS == 0:
                log_demo_status(
                    state, control_dict, speed_kmh, fusion, ego_vehicle, route
                )

            if (
                args.braking_demo
                and braking_demo is not None
                and braking_demo.stage == BrakingDemoStage.COMPLETE
            ):
                if recording_camera is not None:
                    recording_camera.set_status("BRAKING DEMO COMPLETE")
                    for _ in range(20):
                        advance_world(world)
                print("\n[SUCCESS] Braking and automatic-resume demo completed.")
                break

            if (
                args.follow_demo
                and braking_demo is not None
                and braking_demo.stage == BrakingDemoStage.COMPLETE
                and recording_camera is not None
            ):
                recording_camera.set_status(
                    f"SAFE FOLLOWING | LEAD {args.demo_lead_speed:.0f}km/h | "
                    f"EGO {speed_kmh:.1f}km/h"
                )

            if destination_reached(ego_vehicle, route):
                apply_control(ego_vehicle, {"steer": 0.0, "throttle": 0.0, "brake": 1.0})
                metrics.record_destination_completed()
                if recording_camera is not None:
                    recording_camera.set_status("DESTINATION REACHED  |  ROUTE COMPLETE")
                    for _ in range(10):
                        advance_world(world)
                print("\n[SUCCESS] Destination reached — route completed safely.")
                break

    except KeyboardInterrupt:
        print("[run_carla] Interrupted by user.")

    finally:
        metrics.print_summary()
        if config.ENABLE_OPENCV_VISUALIZATION:
            cv2.destroyAllWindows()
        if recording_camera is not None:
            recording_camera.destroy()
        if collision_manager is not None:
            collision_manager.destroy()
        if radar_manager is not None:
            radar_manager.destroy()
        if camera_manager is not None:
            camera_manager.destroy()
        if vehicle_manager is not None:
            vehicle_manager.destroy()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as error:
        print(f"[run_carla] Cannot start: {error}")
        sys.exit(1)
