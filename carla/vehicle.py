"""
vehicle.py

Handles connection to the CARLA server, spawning the ego vehicle at a
fixed, deterministic spawn point, spawning background traffic, and
cleanup of all actors this module created.
"""

import random
import carla


class VehicleManager:
    def __init__(
        self,
        host="127.0.0.1",
        port=2000,
        timeout=10.0,
        ego_blueprint="vehicle.tesla.model3",
        spawn_index=0,
        spawn_transform=None,
    ):
        """
        spawn_index: index into the map's recommended spawn points list.
        Using a fixed index (instead of random.choice) makes every run
        start from the exact same pose, which is essential for repeatable
        debugging of the CNN driving policy.
        """
        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)

        self.world = self.client.get_world()
        self.map = self.world.get_map()
        self.blueprint_library = self.world.get_blueprint_library()

        self.ego_blueprint_name = ego_blueprint
        self.spawn_index = spawn_index
        self.spawn_transform = spawn_transform

        self.ego_vehicle = None
        self.lead_vehicle = None
        self.traffic_vehicles = []
        self.traffic_manager = self.client.get_trafficmanager()
        synchronous = bool(self.world.get_settings().synchronous_mode)
        self.traffic_manager.set_synchronous_mode(synchronous)
        self.traffic_manager.set_random_device_seed(42)
        self.traffic_manager.set_global_distance_to_leading_vehicle(2.5)
        self.traffic_manager.set_hybrid_physics_mode(True)

    # ------------------------------------------------------------------
    # Ego vehicle
    # ------------------------------------------------------------------
    def spawn_lead_vehicle(self, distance=15.0):
        if self.ego_vehicle is None:
            return None

        ego_transform = self.ego_vehicle.get_transform()
        forward = ego_transform.get_forward_vector()

        spawn_location = ego_transform.location + carla.Location(
            x=forward.x * distance,
            y=forward.y * distance,
            z=1.0,
        )

        spawn_transform = carla.Transform(
            spawn_location,
            ego_transform.rotation,
        )

        blueprint = self.blueprint_library.find(
            "vehicle.tesla.model3"
        )

        self.lead_vehicle = self.world.try_spawn_actor(
            blueprint,
            spawn_transform,
        )

        if self.lead_vehicle is None:
            print("[VehicleManager] Could not spawn lead vehicle.")
            return None

        self.lead_vehicle.set_autopilot(
            True,
            self.traffic_manager.get_port(),
        )

        print("[VehicleManager] Lead vehicle spawned.")
        return self.lead_vehicle
        
    def spawn_ego(self):
        spawn_points = self.map.get_spawn_points()

        if not spawn_points:
            raise RuntimeError("Map has no spawn points.")

        if self.spawn_transform is None and not 0 <= self.spawn_index < len(spawn_points):
            raise ValueError(
                f"spawn_index {self.spawn_index} out of range "
                f"(map has {len(spawn_points)} spawn points)."
            )

        spawn_transform = self.spawn_transform or spawn_points[self.spawn_index]

        blueprint = self.blueprint_library.find(self.ego_blueprint_name)
        blueprint.set_attribute("role_name", "ego")

        self.ego_vehicle = self.world.try_spawn_actor(blueprint, spawn_transform)

        if self.ego_vehicle is None:
            raise RuntimeError(
                "Failed to spawn the ego vehicle at the selected source. "
                "The location may be occupied or unsuitable for spawning."
            )

        if self.spawn_transform is None:
            source_label = f"spawn_index={self.spawn_index}"
        else:
            location = spawn_transform.location
            source_label = f"({location.x:.2f}, {location.y:.2f}, {location.z:.2f})"
        print(f"[VehicleManager] Ego vehicle spawned at {source_label}")
        return self.ego_vehicle

    # ------------------------------------------------------------------
    # Background traffic
    # ------------------------------------------------------------------
    def spawn_traffic(
        self,
        count=30,
        seed=42,
        minimum_distance=2.5,
        speed_difference=10.0,
        spawn_clearance=15.0,
        excluded_locations=None,
    ):
        """
        Spawns background traffic and hands it to CARLA's Traffic Manager
        so vehicles drive themselves. Traffic spawn failures (occupied
        spawn points) are skipped rather than raising, since with `count`
        close to the number of available spawn points some collisions
        are expected.
        """
        

        rng = random.Random(seed)
        excluded_locations = list(excluded_locations or [])

        spawn_points = self.map.get_spawn_points()
        rng.shuffle(spawn_points)

        vehicle_blueprints = self.blueprint_library.filter("vehicle.*")
        # 4-wheeled vehicles only (exclude bikes/motorcycles for simpler traffic)
        vehicle_blueprints = [
            bp for bp in vehicle_blueprints
            if int(bp.get_attribute("number_of_wheels")) == 4
        ]

        spawned = 0
        for transform in spawn_points:
            if spawned >= count:
                break

            # Don't spawn on top of the ego vehicle's spawn point
            if self.ego_vehicle is not None:
                ego_loc = self.ego_vehicle.get_location()
                if transform.location.distance(ego_loc) < float(spawn_clearance):
                    continue
            if any(
                transform.location.distance(location) < 8.0
                for location in excluded_locations
            ):
                continue

            blueprint = rng.choice(vehicle_blueprints)
            if blueprint.has_attribute("color"):
                colors = blueprint.get_attribute("color").recommended_values
                blueprint.set_attribute("color", rng.choice(colors))

            actor = self.world.try_spawn_actor(blueprint, transform)
            if actor is None:
                continue

            actor.set_autopilot(True, self.traffic_manager.get_port())
            self.traffic_manager.auto_lane_change(actor, True)
            self.traffic_manager.distance_to_leading_vehicle(
                actor, float(minimum_distance)
            )
            self.traffic_manager.vehicle_percentage_speed_difference(
                actor, float(speed_difference)
            )
            self.traffic_vehicles.append(actor)
            spawned += 1

        print(f"[VehicleManager] Spawned {spawned}/{count} traffic vehicles")
        return self.traffic_vehicles

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def destroy(self):
        for actor in self.traffic_vehicles:
            if actor is not None and actor.is_alive:
                actor.destroy()
        self.traffic_vehicles = []
        
        if self.lead_vehicle is not None:
            if self.lead_vehicle.is_alive:
                self.lead_vehicle.destroy()
            self.lead_vehicle = None

        if self.ego_vehicle is not None and self.ego_vehicle.is_alive:
            self.ego_vehicle.destroy()
            self.ego_vehicle = None

        print("[VehicleManager] All vehicles destroyed")
