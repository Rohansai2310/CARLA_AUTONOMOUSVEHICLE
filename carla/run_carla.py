"""
run_carla.py

Main entry point for the autonomous driving stack in CARLA 0.9.16.

Loop:
    Camera -> Radar -> Traffic Rules -> Behavior Manager -> Select Controller -> VehicleControl

This file contains no driving logic of its own. It wires the existing
modules together and drives the simulation loop.
"""

import argparse
import sys
import time

import cv2

cv2.setNumThreads(1)

CARLA_PYTHONAPI = "/home/rohan-sai/CARLA/CARLA_0.9.16/PythonAPI/carla"

if CARLA_PYTHONAPI not in sys.path:
    sys.path.insert(0, CARLA_PYTHONAPI)

import carla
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


def mode_label(state):
    """Which controller is currently driving steering, for logging."""
    if state in (BehaviorState.CRUISE, BehaviorState.CAUTION):
        return "CNN"
    if state in (BehaviorState.JUNCTION, BehaviorState.FOLLOW):
        return "PurePursuit"
    return "STOP"


def traffic_light_label(traffic_info):
    light = traffic_info.get("traffic_light")
    return light.name if light is not None else "NONE"


def log_status(state, control_dict, speed_kmh, traffic_info, radar_reading):
    radar_label = f"{radar_reading[0]:.1f}m" if radar_reading is not None else "None"
    print(
        f"{mode_label(state)} | State: {state.name} | "
        f"Speed: {speed_kmh:.1f} km/h | Steer: {control_dict['steer']:.2f} | "
        f"Light: {traffic_light_label(traffic_info)} | Radar: {radar_label}"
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
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    vehicle_manager = None
    camera_manager = None
    radar_manager = None
    collision_manager = None
    metrics = SafetyMetrics()

    try:
        # ------------------------------------------------------------
        # Vehicles (VehicleManager owns its own client/world connection)
        # ------------------------------------------------------------
        vehicle_manager = VehicleManager(spawn_index=config.EGO_SPAWN_INDEX)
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

        # ------------------------------------------------------------
        # Route: ego's actual spawned location -> configured destination
        # ------------------------------------------------------------
        destination = selection.destination.location

        route_planner = RoutePlanner(world)
        route_planner.set_destination(ego_vehicle.get_location(), destination)
        route = route_planner.route

        vehicle_manager.spawn_traffic(
            count=config.TRAFFIC_COUNT,
            minimum_distance=config.TRAFFIC_MIN_DISTANCE_M,
            speed_difference=config.TRAFFIC_SPEED_DIFFERENCE_PERCENT,
            spawn_clearance=config.TRAFFIC_SPAWN_CLEARANCE_M,
        )
        if config.SPAWN_LEAD_VEHICLE:
            vehicle_manager.spawn_lead_vehicle(
                distance=config.LEAD_VEHICLE_DISTANCE_M
            )

        draw_route(world, route)

        print("=" * 60)
        print("Destination Selected")
        print(destination)
        print("=" * 60)

        # ------------------------------------------------------------
        # Controllers / behavior / rules
        # ------------------------------------------------------------
        pure_pursuit = PurePursuitController()
        controller = Controller(target_speed_kmh=config.TARGET_SPEED_KMH)
        vision_controller = VisionController()

        steering_fusion = SteeringFusion()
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
            pose = localization.update()
            print("\n========== LOCALIZATION ==========")
            print("Location :", pose["location"])
            print("Rotation :", pose["rotation"])
            print("Velocity :", pose["velocity"])
            print("=================================\n")

        # ------------------------------------------------------------
        # Main control loop
        # ------------------------------------------------------------
        while True:
            advance_world(world)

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

            target_speed = acc.update(perception.obstacle_assessment, speed_kmh)
            if state == BehaviorState.JUNCTION:
                target_speed = max(target_speed, 8.0)
            controller.set_target_speed(target_speed)

            print("\n========== PERCEPTION ==========")
            print("Lane Center      :", perception.lane_center)
            print("Lane Angle       :", perception.lane_angle)
            print("Vehicle Ahead    :", perception.vehicle_ahead)
            print("Front Distance   :", perception.front_distance)
            print("Traffic Light    :", perception.traffic_light)
            print("Speed Limit      :", perception.speed_limit)
            print("Threat Level     :", perception.obstacle_assessment.level.name)
            print("Threat Reason    :", perception.obstacle_assessment.reason)
            print("Tracked Obstacles:", len(perception.obstacles))
            print("===============================\n")
            

            # --------------------------------------------------
            # CNN Steering
            # --------------------------------------------------
            cnn_steer = controller.get_cnn_steering(frame_rgb)

            # --------------------------------------------------
            # Vision Steering
            # --------------------------------------------------
            print("1")
            vision_steer = vision_controller.compute_steering(
                perception.lane_center,
                perception.lane_angle,
                perception.lane_confidence,
                frame_rgb.shape[1],
            )

            # --------------------------------------------------
            # Pure Pursuit Steering
            # --------------------------------------------------
            print("2")
            pp_steer = pure_pursuit.run_step(
                ego_vehicle,
                route,
            )

            # --------------------------------------------------
            # Steering Fusion
            # --------------------------------------------------
            print("3")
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
            print("4")
            speed = controller.compute_control(
                
                speed_kmh,
                
            )
            print("5")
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

            print("\n========== STEERING ==========")
            print("CNN           :", cnn_steer)
            print("Vision        :", vision_steer)
            print("Pure Pursuit  :", pp_steer)
            print("Final         :", fusion["steer"])
            print("Source        :", fusion["source"])
            print("==============================")

            if config.ENABLE_OPENCV_VISUALIZATION:
                draw_obstacle_debug(frame_rgb, perception)
            
            apply_control(ego_vehicle, control_dict)
            log_status(state, control_dict, speed_kmh, traffic_info, radar_reading)

            if destination_reached(ego_vehicle, route):
                apply_control(ego_vehicle, {"steer": 0.0, "throttle": 0.0, "brake": 1.0})
                metrics.record_destination_completed()
                print("[run_carla] Destination Reached")
                break
        
            print("----------------------------------------")
            print("Radar :", radar_reading)
            print("ACC Target Speed :", target_speed)
            print("----------------------------------------")

    except KeyboardInterrupt:
        print("[run_carla] Interrupted by user.")

    finally:
        metrics.print_summary()
        if config.ENABLE_OPENCV_VISUALIZATION:
            cv2.destroyAllWindows()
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
