"""Optional third-person camera that records a CARLA run to an MP4 file."""

from pathlib import Path
import threading

import carla
import cv2
import numpy as np


class RecordingCameraManager:
    def __init__(self, vehicle, output_path, width=1280, height=720, fps=10.0):
        self.vehicle = vehicle
        self.world = vehicle.get_world()
        self.output_path = Path(output_path).expanduser().resolve()
        self.width = width
        self.height = height
        self.fps = fps
        self.sensor = None
        self.writer = None
        self._lock = threading.Lock()
        self._active = False
        self.status = "AUTONOMOUS ROUTE COMPLETION"

    def spawn(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        blueprint = self.world.get_blueprint_library().find("sensor.camera.rgb")
        blueprint.set_attribute("image_size_x", str(self.width))
        blueprint.set_attribute("image_size_y", str(self.height))
        blueprint.set_attribute("fov", "90")
        blueprint.set_attribute("sensor_tick", str(1.0 / self.fps))

        transform = carla.Transform(
            carla.Location(x=-6.5, z=3.0),
            carla.Rotation(pitch=-12.0),
        )
        self.sensor = self.world.spawn_actor(
            blueprint,
            transform,
            attach_to=self.vehicle,
            attachment_type=carla.AttachmentType.SpringArmGhost,
        )
        self.writer = cv2.VideoWriter(
            str(self.output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (self.width, self.height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {self.output_path}")
        self._active = True
        self.sensor.listen(self._on_frame)
        print(f"[Recording] Saving chase-camera video to {self.output_path}")

    def set_status(self, status):
        self.status = status

    def _on_frame(self, image):
        if not self._active:
            return
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        frame = array.reshape((image.height, image.width, 4))[:, :, :3].copy()

        # Add a compact status overlay without obscuring the road or vehicle.
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, 82), (32, 40, 91), -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        cv2.rectangle(frame, (0, 0), (12, 82), (22, 130, 245), -1)
        cv2.putText(
            frame, "CARLA AUTONOMOUS VEHICLE", (38, 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2,
        )
        cv2.putText(
            frame, self.status, (38, 66),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (22, 130, 245), 2,
        )
        cv2.circle(frame, (self.width - 42, 40), 9, (30, 30, 230), -1)
        cv2.putText(
            frame, "REC", (self.width - 105, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
        )

        with self._lock:
            if self._active and self.writer is not None:
                self.writer.write(frame)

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
        with self._lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
        print(f"[Recording] Video saved: {self.output_path}")
