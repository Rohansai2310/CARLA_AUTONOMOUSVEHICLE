"""
run_carla.py

Main entry point for the autonomous driving stack in CARLA 0.9.16.

Loop:
    Camera -> Radar -> Traffic Rules -> Behavior Manager -> Select Controller -> VehicleControl

This file contains no driving logic of its own. It wires the existing
modules together and drives the simulation loop.
"""

import sys




CARLA_PYTHONAPI = "/home/rohan-sai/CARLA/CARLA_0.9.16/PythonAPI/carla"

if CARLA_PYTHONAPI not in sys.path:
    sys.path.insert(0, CARLA_PYTHONAPI)

import carla

import carla
import carla

import config
from vehicle import VehicleManager
from camera import CameraManager, RadarManager, CollisionManager
from controller import Controller
from route_planner import RoutePlanner
from waypoint_controller import PurePursuitController
from behavior_manager import BehaviorManager, BehaviorState
from traffic_rules import TrafficRules
from adaptive_cruise_control import AdaptiveCruiseControl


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


def mode_label(state):
    """Which controller is currently driving steering, for logging."""
    if state == BehaviorState.CRUISE:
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
def compute_pure_pursuit_and_pid(pure_pursuit, controller, vehicle, route, frame_rgb, speed_kmh, radar_reading):
    """JUNCTION / FOLLOW: Pure Pursuit owns steering, PID owns throttle/brake."""
    steer = pure_pursuit.run_step(vehicle, route)
    pid_control = controller.compute_control(frame_rgb, speed_kmh, radar_reading)

    return {
        "steer": steer,
        "throttle": pid_control["throttle"],
        "brake": pid_control["brake"],
    }


def compute_cnn_and_pid(controller, frame_rgb, speed_kmh, radar_reading):
    """CRUISE: CNN owns steering, PID owns throttle/brake."""
    return controller.compute_control(frame_rgb, speed_kmh, radar_reading)


def select_control(state, pure_pursuit, controller, vehicle, route, frame_rgb, speed_kmh, radar_reading):
    """Map the current BehaviorState to a concrete control dict."""
    if state == BehaviorState.STOP_AT_RED:
        return {"steer": 0.0, "throttle": 0.0, "brake": 1.0}

    if state in (BehaviorState.JUNCTION, BehaviorState.FOLLOW):
        return compute_pure_pursuit_and_pid(
            pure_pursuit, controller, vehicle, route, frame_rgb, speed_kmh, radar_reading
        )

    if state == BehaviorState.CRUISE:
        return compute_cnn_and_pid(controller, frame_rgb, speed_kmh, radar_reading)

    if state in (BehaviorState.STOP, BehaviorState.EMERGENCY):
        return {"steer": 0.0, "throttle": 0.0, "brake": 1.0}

    # Safety net for any state not explicitly handled above.
    return {"steer": 0.0, "throttle": 0.0, "brake": 1.0}


# ==============================================================================
# Main
# ==============================================================================
def main():
    vehicle_manager = None
    camera_manager = None
    radar_manager = None
    collision_manager = None

    try:
        # ------------------------------------------------------------
        # Vehicles (VehicleManager owns its own client/world connection)
        # ------------------------------------------------------------
        vehicle_manager = VehicleManager(spawn_index=config.EGO_SPAWN_INDEX)
        ego_vehicle = vehicle_manager.spawn_ego()
        vehicle_manager.spawn_traffic(
        count=config.TRAFFIC_COUNT)
        vehicle_manager.spawn_lead_vehicle(distance=15.0)
        
        

        world = vehicle_manager.world

        # ------------------------------------------------------------
        # Sensors
        # ------------------------------------------------------------
        camera_manager = CameraManager(ego_vehicle)
        camera_manager.spawn_camera()

        radar_manager = RadarManager(ego_vehicle)
        radar_manager.spawn_radar()

        collision_manager = CollisionManager(ego_vehicle)
        collision_manager.spawn_sensor()

        # ------------------------------------------------------------
        # Route: ego's actual spawned location -> configured destination
        # ------------------------------------------------------------
        destination = vehicle_manager.map.get_spawn_points()[config.DESTINATION_INDEX].location

        route_planner = RoutePlanner(world)
        route_planner.set_destination(ego_vehicle.get_location(), destination)
        route = route_planner.route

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
        behavior_manager = BehaviorManager()
        traffic_rules = TrafficRules()
        acc = AdaptiveCruiseControl(desired_speed=config.TARGET_SPEED_KMH,safe_distance=config.ACC_DISTANCE,)

        # ------------------------------------------------------------
        # Wait for first camera frame before entering the control loop
        # ------------------------------------------------------------
        while camera_manager.get_frame() is None:
            world.wait_for_tick()

        # ------------------------------------------------------------
        # Main control loop
        # ------------------------------------------------------------
        while True:
            world.wait_for_tick()

            if collision_manager.get_last_collision() is not None:
                apply_control(ego_vehicle, {"steer": 0.0, "throttle": 0.0, "brake": 1.0})
                print("[run_carla] Collision detected. Vehicle stopped.")
                break

            frame_rgb = camera_manager.get_frame()
            radar_reading = radar_manager.get_closest_obstacle()
            speed_kmh = get_speed_kmh(ego_vehicle)
            target_speed = acc.update(radar_reading)
            controller.set_target_speed(target_speed)

            traffic_info = traffic_rules.get_traffic_info(ego_vehicle,radar_reading)
            state = behavior_manager.update(ego_vehicle, route, traffic_info)

            control_dict = select_control(
                state, pure_pursuit, controller, ego_vehicle, route, frame_rgb, speed_kmh, radar_reading
            )

            apply_control(ego_vehicle, control_dict)
            log_status(state, control_dict, speed_kmh, traffic_info, radar_reading)

            if destination_reached(ego_vehicle, route):
                apply_control(ego_vehicle, {"steer": 0.0, "throttle": 0.0, "brake": 1.0})
                print("[run_carla] Destination Reached")
                break
        
          
            print("----------------------------------------")
            print("Radar :", radar_reading)
            print("ACC Target Speed :", target_speed)
            print("----------------------------------------")

    except KeyboardInterrupt:
        print("[run_carla] Interrupted by user.")

    finally:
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
    except RuntimeError as error:
        print(f"[run_carla] CARLA runtime error: {error}")
        sys.exit(1)