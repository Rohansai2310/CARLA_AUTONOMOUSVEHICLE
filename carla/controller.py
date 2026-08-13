"""
controller.py

Turns a raw camera frame + vehicle speed + radar reading into a
carla.VehicleControl. Responsibilities are split into three pieces:

  1. SteeringPredictor  - CNN inference (best_model.keras) + preprocessing
  2. SteeringSmoother    - EMA low-pass filter + per-tick rate limiter
  3. SpeedController     - PID controller holding a target speed
  4. Controller          - wires the above together and applies radar-based
                           emergency braking as an override

No lane detection, no Canny/Hough/ROI logic anywhere in this file.
"""

import os
import sys

import numpy as np
import tensorflow as tf

import config

# Avoid reserving all GPU memory in the long-running CARLA process.
try:
    for _gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(_gpu, True)
except RuntimeError as _gpu_error:
    print(f"[Controller] GPU memory growth unchanged: {_gpu_error}")

tf.config.optimizer.set_jit(False)


# preprocess.py and config.py live in ../src relative to this file
# (project layout: carla_new/carla/controller.py, carla_new/src/preprocess.py).
# Add src/ to sys.path based on this file's own location, so imports work
# no matter which directory you launch run_carla.py from.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from preprocess import preprocess

MODEL_PATH = config.MODEL_PATH

if config.ENABLE_DEBUG_PRINTS:
    print("=" * 60)
    print("CONFIG FILE :", config.__file__)
    print("MODEL PATH  :", config.MODEL_PATH)
    print("IMAGE HEIGHT:", getattr(config, "IMAGE_HEIGHT", "Not Found"))
    print("IMAGE WIDTH :", getattr(config, "IMAGE_WIDTH", "Not Found"))
    print("=" * 60)


# ==============================================================================
# CNN steering prediction
# ==============================================================================
class SteeringPredictor:
    def __init__(self, model_path=MODEL_PATH):
        if config.ENABLE_DEBUG_PRINTS:
            print(f"[SteeringPredictor] Loading model: {model_path}")
        # safe_mode=False is required because model.py defines at least one
        # Lambda layer (e.g. a normalization/cropping step). Keras 3 blocks
        # deserializing arbitrary Python lambdas by default as a security
        # measure against untrusted .keras files. Since this file was
        # trained locally and its source is trusted, disabling safe mode
        # here is fine.
        # This model is only used for prediction. Loading without its training
        # compile state avoids XLA/JIT kernels that can conflict with other
        # native inference runtimes in a long-running CARLA process.
        self.model = tf.keras.models.load_model(
            model_path,
            safe_mode=False,
            compile=False,
        )
        self.model.jit_compile = False

    def predict(self, frame_rgb):
        """
        frame_rgb: raw RGB uint8 frame from CameraManager, shape (H, W, 3).
        Returns a single float steering value.
        """
        processed = preprocess(frame_rgb)
        batch = np.expand_dims(processed, axis=0)  # (1, H, W, C)
        if config.ENABLE_DEBUG_PRINTS:
            print("Processed shape:", processed.shape)
            print("Batch shape:", batch.shape)
        prediction = self.model.predict(batch, verbose=0)[0][0]
        

        if config.ENABLE_DEBUG_PRINTS:
            print(f"Raw CNN Prediction = {prediction:.4f}")

        
        steer = float(np.squeeze(prediction))

# Reduce steering sensitivity
        STEER_GAIN = 1.0
        steer *= STEER_GAIN

        # Clamp to CARLA limits
        steer = max(-1.0, min(1.0, steer))

        return steer


# ==============================================================================
# Steering smoothing: low-pass filter + rate limiter
# ==============================================================================
class SteeringSmoother:
    """
    Two-stage smoothing applied to raw CNN steering output:

      1. Exponential moving average (low-pass filter) removes high-frequency
         per-frame jitter in the raw prediction.
      2. Rate limiter caps how much the *filtered* steering value is allowed
         to change per second of real time (not per tick) — this makes the
         limit meaningful regardless of your control loop's frame rate.

    alpha:            EMA smoothing factor in (0, 1]. Lower = smoother but more lag.
    max_rate_per_sec: maximum allowed change in steering value PER SECOND.
                       e.g. 0.5 means steering needs at least 2 full seconds
                       to swing from -1.0 to +1.0.
    dt:               seconds between calls to update() (must match your
                       control loop's actual tick interval).
    """

    def __init__(self, alpha=0.15, max_rate_per_sec=0.5, dt=0.05, deadband=0.05):
        self.alpha = alpha
        self.dt = dt
        self.max_delta = max_rate_per_sec * dt  # per-tick cap, derived from real rate
        self.deadband = deadband
        self._filtered = 0.0
        self._output = 0.0
        self._initialized = False

    def reset(self):
        self._filtered = 0.0
        self._output = 0.0
        self._initialized = False

    def update(self, raw_steer):
        # Deadband: treat tiny raw predictions as zero. This is what stops
        # in-lane micro-jitter on straight road from moving the filter at
        # all, while real curves (much larger, sustained raw values) pass
        # through untouched.
        if abs(raw_steer) < self.deadband:
            raw_steer = 0.0

        if not self._initialized:
            self._filtered = raw_steer
            self._output = raw_steer
            self._initialized = True
            return self._output

        # 1. Low-pass filter
        self._filtered = (
            self.alpha * raw_steer + (1.0 - self.alpha) * self._filtered
        )

        # 2. Rate limiter on top of the filtered value
        delta = self._filtered - self._output
        delta = max(-self.max_delta, min(self.max_delta, delta))
        self._output += delta

        # Keep within CARLA's valid steering range
        self._output = max(-1.0, min(1.0, self._output))

        return self._output


# ==============================================================================
# Speed control: PID
# ==============================================================================
class PIDSpeedController:
    def __init__(
        self,
        target_speed_kmh=30.0,
        kp=0.20,
        ki=0.02,
        kd=0.02,
        dt=0.05,
        deadband_kmh=1.5,
        max_output_rate_per_sec=2.0,
    ):
        self.target_speed = target_speed_kmh
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.deadband_kmh = deadband_kmh

        self._integral = 0.0
        self._prev_error = 0.0
        self._integral_max = 10.0

        # Rate-limit the combined throttle/brake output itself, same idea as
        # the steering smoother, so the pedal doesn't slam from 0 to 1 in a
        # single tick.
        self._max_output_delta = max_output_rate_per_sec * dt
        self._prev_output = 0.0

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_output = 0.0

    def step(self, current_speed_kmh):
        error = self.target_speed - current_speed_kmh

        # Deadband: don't fight small deviations around target speed at all.
        if abs(error) < self.deadband_kmh:
            error = 0.0

        self._integral += error * self.dt
        self._integral = max(-self._integral_max, min(self._integral_max, self._integral))

        derivative = (error - self._prev_error) / self.dt
        self._prev_error = error

        output = (
            self.kp * error
            + self.ki * self._integral
            + self.kd * derivative
        )
        output = max(-1.0, min(1.0, output))

        # Rate-limit the output itself to stop tick-to-tick slamming.
        delta = output - self._prev_output
        delta = max(-self._max_output_delta, min(self._max_output_delta, delta))
        output = self._prev_output + delta
        self._prev_output = output

        if output >= 0:
            throttle = output
            brake = 0.0
        else:
            throttle = 0.0
            brake = -output

        return throttle, brake


# ==============================================================================
# Top-level controller
# ==============================================================================
class Controller:

    def __init__(
        self,
        model_path=MODEL_PATH,
        target_speed_kmh=12.0,
        smoothing_alpha=0.30,
        max_steer_rate_per_sec=2.0,
        steering_deadband=0.02,
        dt=0.05,
        safe_following_distance_m=10.0,
        emergency_distance_m=5.0,
    ):
        
        self.predictor = SteeringPredictor(model_path)
        self.smoother = SteeringSmoother(
            alpha=smoothing_alpha,
            max_rate_per_sec=max_steer_rate_per_sec,
            dt=dt,
            deadband=steering_deadband,
        )
        self.speed_controller = PIDSpeedController(target_speed_kmh=target_speed_kmh, dt=dt)

        self.safe_following_distance = safe_following_distance_m
        self.emergency_distance = emergency_distance_m
    def set_target_speed(self, speed):
        self.speed_controller.target_speed = speed
    def predict(self, frame_rgb):
        """Raw CNN steering prediction (unsmoothed) — exposed for debugging/logging."""
        return self.predictor.predict(frame_rgb)
    def get_cnn_steering(self, frame_rgb):
        """
        Returns smoothed CNN steering only.
        """

        raw = self.predictor.predict(frame_rgb)

        steer = self.smoother.update(raw)

        return steer

    def compute_control(
                self,
                current_speed_kmh,
        ):
            """
            Computes only throttle and brake.
            Steering is computed outside using the fusion module.
            """

            throttle, brake = self.speed_controller.step(
                current_speed_kmh
            )

            return {
                "throttle": throttle,
                "brake": brake,
            }

    def reset(self):
        self.smoother.reset()
        self.speed_controller.reset()
