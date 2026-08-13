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
import time

import numpy as np
import carla
from perception.obstacle_types import RadarDetection


class CameraManager:
    def __init__(
        self,
        vehicle,
        width=800,
        height=600,
        fov=90,
        x=2.5,
        z=1.5,
        sensor_tick=0.1,
    ):
        self.vehicle = vehicle
        self.world = vehicle.get_world()
        self.blueprint_library = self.world.get_blueprint_library()

        self.width = width
        self.height = height
        self.fov = fov
        self.mount_x = x
        self.mount_z = z
        self.sensor_tick = sensor_tick

        self.sensor = None
        self._latest_frame = None
        self._latest_timestamp = 0.0

    def spawn_camera(self):
        camera_bp = self.blueprint_library.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(self.width))
        camera_bp.set_attribute("image_size_y", str(self.height))
        camera_bp.set_attribute("fov", str(self.fov))
        camera_bp.set_attribute("sensor_tick", str(self.sensor_tick))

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
        try:
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((image.height, image.width, 4))  # BGRA
            bgr = array[:, :, :3]
            rgb = bgr[:, :, ::-1]  # BGR -> RGB
            self._latest_frame = np.ascontiguousarray(rgb)
            self._latest_timestamp = float(
                getattr(image, "timestamp", time.monotonic())
            )
        except Exception as error:
            print(f"[CameraManager] Dropped invalid camera frame: {error}")

    def get_frame(self):
        """Returns the latest RGB frame (H, W, 3) uint8, or None if not ready yet."""
        return self._latest_frame

    def get_timestamp(self):
        return self._latest_timestamp

    def destroy(self):
        if self.sensor is not None:
            try:
                if self.sensor.is_alive:
                    self.sensor.stop()
                    self.sensor.destroy()
            except RuntimeError:
                pass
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
        sensor_tick=0.1,
        points_per_second=700,
    ):
        self.vehicle = vehicle
        self.world = vehicle.get_world()
        self.blueprint_library = self.world.get_blueprint_library()

        self.horizontal_fov = horizontal_fov
        self.vertical_fov = vertical_fov
        self.range_m = range_m
        self.mount_x = x
        self.mount_z = z
        self.sensor_tick = sensor_tick
        self.points_per_second = points_per_second

        self.sensors = {}
        self._detections = {}

    def _spawn_one(self, name, transform, horizontal_fov=None, range_m=None):
        radar_bp = self.blueprint_library.find("sensor.other.radar")
        radar_bp.set_attribute("horizontal_fov", str(horizontal_fov or self.horizontal_fov))
        radar_bp.set_attribute("vertical_fov", str(self.vertical_fov))
        radar_bp.set_attribute("range", str(range_m or self.range_m))
        radar_bp.set_attribute("points_per_second", str(self.points_per_second))
        radar_bp.set_attribute("sensor_tick", str(self.sensor_tick))
        sensor = self.world.spawn_actor(
            radar_bp, transform, attach_to=self.vehicle
        )
        sensor.listen(lambda data, sensor_name=name: self._on_radar(sensor_name, data))
        self.sensors[name] = sensor
        self._detections[name] = []
        return sensor

    def spawn_radar(self):
        self._spawn_one(
            "front",
            carla.Transform(carla.Location(x=self.mount_x, z=self.mount_z)),
        )

        print("[RadarManager] Front emergency-braking radar spawned")
        return self.sensors["front"]

    def _on_radar(self, sensor_name, radar_data):
        detections = []
        azimuth_limit = math.radians(12.0 if sensor_name == "front" else 30.0)
        for detection in radar_data:
            if abs(detection.azimuth) > azimuth_limit:
                continue
            if abs(detection.altitude) > azimuth_limit:
                continue
            if detection.depth < 0.5:
                # Too close / likely ground clutter right at the sensor
                continue

            detections.append(
                RadarDetection(
                    distance=float(detection.depth),
                    relative_velocity=float(detection.velocity),
                    azimuth=float(detection.azimuth),
                    altitude=float(detection.altitude),
                    timestamp=float(getattr(radar_data, "timestamp", time.monotonic())),
                    sensor=sensor_name,
                )
            )
        # A CARLA radar reports a point cloud, not one point per object. Keep
        # the nearest return in each small angular bin to avoid creating a
        # separate track for every ray on the same obstacle.
        angular_bins = {}
        for item in detections:
            key = round(math.degrees(item.azimuth) / 2.0)
            previous = angular_bins.get(key)
            if previous is None or item.distance < previous.distance:
                angular_bins[key] = item
        self._detections[sensor_name] = sorted(
            angular_bins.values(), key=lambda item: item.distance
        )

    def get_detections(self, now=None, max_age=0.5):
        if now is None:
            now = max(
                (item.timestamp for values in self._detections.values() for item in values),
                default=0.0,
            )
        return [
            item for values in self._detections.values() for item in values
            if now - item.timestamp <= max_age
        ]

    def get_closest_obstacle(self):
        """Returns (distance_m, relative_velocity_m_s) or None if nothing detected."""
        front = self._detections.get("front", [])
        if not front:
            return None
        closest = front[0]
        return closest.distance, closest.relative_velocity

    def destroy(self):
        for sensor in self.sensors.values():
            if sensor is None:
                continue
            try:
                if sensor.is_alive:
                    sensor.stop()
                    sensor.destroy()
            except RuntimeError:
                pass
        self.sensors = {}
        self._detections = {}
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
        self._active = False

    def spawn_sensor(self):
        collision_bp = self.blueprint_library.find("sensor.other.collision")
        self.sensor = self.world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=self.vehicle
        )
        self._active = True
        self.sensor.listen(self._on_collision)
        print("[CollisionManager] Collision sensor spawned")
        return self.sensor

    def _on_collision(self, event):
        if not self._active:
            return
        try:
            other = event.other_actor
            other_type = other.type_id if other is not None else "unknown"
        except RuntimeError:
            # The other actor can disappear while an asynchronous collision
            # callback is still queued during simulator shutdown.
            return

        impulse = event.normal_impulse
        magnitude = (impulse.x**2 + impulse.y**2 + impulse.z**2) ** 0.5

        self._last_collision = (other_type, magnitude)
        print(f"\n[COLLISION] hit '{other_type}'  impulse={magnitude:.1f}")

    def get_last_collision(self):
        """Returns (other_actor_type, impulse_magnitude) or None if no collision yet."""
        return self._last_collision

    def destroy(self):
        self._active = False
        if self.sensor is not None:
            try:
                if self.sensor.is_alive:
                    self.sensor.stop()
                    self.sensor.destroy()
            except RuntimeError:
                pass
            self.sensor = None
        print("[CollisionManager] Collision sensor destroyed")
