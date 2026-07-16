"""
camera.py

Owns the two sensors the driving stack needs:
  - CameraManager: RGB camera -> raw numpy frames (RGB, uint8) for the CNN.
  - RadarManager:  forward radar -> nearest-obstacle distance/relative
                   velocity, used by controller.py for emergency braking.

This module does NOT do any lane detection, edge detection, or image
preprocessing beyond color-channel conversion. Model-specific
preprocessing (resize/normalize) lives in preprocess.py and is applied
in controller.py.
"""

import math

import numpy as np
import carla


class CameraManager:
    def __init__(
        self,
        vehicle,
        width=800,
        height=600,
        fov=90,
        x=2.5,
        z=1.5,
    ):
        self.vehicle = vehicle
        self.world = vehicle.get_world()
        self.blueprint_library = self.world.get_blueprint_library()

        self.width = width
        self.height = height
        self.fov = fov
        self.mount_x = x
        self.mount_z = z

        self.sensor = None
        self._latest_frame = None

    def spawn_camera(self):
        camera_bp = self.blueprint_library.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(self.width))
        camera_bp.set_attribute("image_size_y", str(self.height))
        camera_bp.set_attribute("fov", str(self.fov))

        transform = carla.Transform(
            carla.Location(x=self.mount_x, z=self.mount_z)
        )

        self.sensor = self.world.spawn_actor(
            camera_bp, transform, attach_to=self.vehicle
        )
        self.sensor.listen(self._on_image)

        print("[CameraManager] RGB camera spawned")
        return self.sensor

    def _on_image(self, image):
        # CARLA's raw buffer is BGRA. Convert to RGB here so every
        # downstream consumer (preprocess.py, model) sees the same
        # channel order the AgentHuman training images used.
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))  # BGRA
        bgr = array[:, :, :3]
        rgb = bgr[:, :, ::-1]  # BGR -> RGB
        self._latest_frame = np.ascontiguousarray(rgb)

    def get_frame(self):
        """Returns the latest RGB frame (H, W, 3) uint8, or None if not ready yet."""
        return self._latest_frame

    def destroy(self):
        if self.sensor is not None and self.sensor.is_alive:
            self.sensor.stop()
            self.sensor.destroy()
            self.sensor = None
        print("[CameraManager] Camera destroyed")


class RadarManager:
    """
    Forward-facing radar used purely for obstacle distance / closing-speed
    estimation and emergency braking. No lane or steering logic here.
    """

    def __init__(
        self,
        vehicle,
        horizontal_fov=25.0,
        vertical_fov=10.0,
        range_m=30.0,
        x=2.0,
        z=1.0,
    ):
        self.vehicle = vehicle
        self.world = vehicle.get_world()
        self.blueprint_library = self.world.get_blueprint_library()

        self.horizontal_fov = horizontal_fov
        self.vertical_fov = vertical_fov
        self.range_m = range_m
        self.mount_x = x
        self.mount_z = z

        self.sensor = None
        # (distance_m, relative_velocity_m_s) of the closest in-path detection
        self._closest = None

    def spawn_radar(self):
        radar_bp = self.blueprint_library.find("sensor.other.radar")
        radar_bp.set_attribute("horizontal_fov", str(self.horizontal_fov))
        radar_bp.set_attribute("vertical_fov", str(self.vertical_fov))
        radar_bp.set_attribute("range", str(self.range_m))

        transform = carla.Transform(
            carla.Location(x=self.mount_x, z=self.mount_z)
        )

        self.sensor = self.world.spawn_actor(
            radar_bp, transform, attach_to=self.vehicle
        )
        self.sensor.listen(self._on_radar)

        print("[RadarManager] Radar spawned")
        return self.sensor

    def _on_radar(self, radar_data):
        closest_depth = None
        closest_velocity = 0.0

        # Only consider detections close to the vehicle's forward axis
        # (small azimuth/altitude) to approximate "in our lane", and
        # ignore ground clutter by requiring a minimum depth.
        azimuth_limit = math.radians(10.0)

        for detection in radar_data:
            if abs(detection.azimuth) > azimuth_limit:
                continue
            if abs(detection.altitude) > azimuth_limit:
                continue
            if detection.depth < 0.5:
                # Too close / likely ground clutter right at the sensor
                continue

            if closest_depth is None or detection.depth < closest_depth:
                closest_depth = detection.depth
                closest_velocity = detection.velocity

        if closest_depth is not None:
            self._closest = (closest_depth, closest_velocity)
        else:
            self._closest = None

    def get_closest_obstacle(self):
        """Returns (distance_m, relative_velocity_m_s) or None if nothing detected."""
        return self._closest

    def destroy(self):
        if self.sensor is not None and self.sensor.is_alive:
            self.sensor.stop()
            self.sensor.destroy()
            self.sensor = None
        print("[RadarManager] Radar destroyed")


class CollisionManager:
    """
    Detects actual collisions via CARLA's collision sensor, so "stuck" or
    "crashed" states can be confirmed directly instead of inferred from
    speed/throttle alone.
    """

    def __init__(self, vehicle):
        self.vehicle = vehicle
        self.world = vehicle.get_world()
        self.blueprint_library = self.world.get_blueprint_library()

        self.sensor = None
        self._last_collision = None  # (other_actor_type, impulse_magnitude)

    def spawn_sensor(self):
        collision_bp = self.blueprint_library.find("sensor.other.collision")
        self.sensor = self.world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=self.vehicle
        )
        self.sensor.listen(self._on_collision)
        print("[CollisionManager] Collision sensor spawned")
        return self.sensor

    def _on_collision(self, event):
        other = event.other_actor
        other_type = other.type_id if other is not None else "unknown"

        impulse = event.normal_impulse
        magnitude = (impulse.x**2 + impulse.y**2 + impulse.z**2) ** 0.5

        self._last_collision = (other_type, magnitude)
        print(f"\n[COLLISION] hit '{other_type}'  impulse={magnitude:.1f}")

    def get_last_collision(self):
        """Returns (other_actor_type, impulse_magnitude) or None if no collision yet."""
        return self._last_collision

    def destroy(self):
        if self.sensor is not None and self.sensor.is_alive:
            self.sensor.stop()
            self.sensor.destroy()
            self.sensor = None
        print("[CollisionManager] Collision sensor destroyed")