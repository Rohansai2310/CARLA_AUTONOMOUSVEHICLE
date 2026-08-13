"""
============================================================
CARLA Autonomous Driving Configuration
============================================================

This file contains all configurable parameters used across
the autonomous driving project.

Modify values here instead of changing individual modules.
"""
import os
from pathlib import Path
# ============================================================
# Simulation
# ============================================================

TICK_DT = 0.10


# ============================================================
# Vehicle
# ============================================================

EGO_SPAWN_INDEX = 0
DESTINATION_INDEX = 30
TRAFFIC_COUNT = 10
SPAWN_LEAD_VEHICLE = False
LEAD_VEHICLE_DISTANCE_M = 20.0
TRAFFIC_MIN_DISTANCE_M = 2.5
TRAFFIC_SPEED_DIFFERENCE_PERCENT = 10.0
TRAFFIC_SPAWN_CLEARANCE_M = 15.0


TARGET_SPEED_KMH = 18.0


# ============================================================
# Pure Pursuit Controller
# ============================================================

WHEEL_BASE = 2.8

LOOKAHEAD_MIN = 4.0
LOOKAHEAD_MAX = 12.0
LOOKAHEAD_GAIN = 0.35

MAX_STEER = 1.0
MAX_STEER_DELTA = 0.08

# Final steering-fusion stabilization.  The fusion layer can switch sources
# between frames, so its output needs its own smoothing after source selection.
FUSION_SMOOTHING_ALPHA = 0.35
FUSION_MAX_STEER_DELTA = 0.08
FUSION_ROUTE_WEIGHT = 0.80

SEARCH_WINDOW = 25


# ============================================================
# Behavior Manager
# ============================================================

JUNCTION_LOOKAHEAD_DISTANCE = 5.0


# ============================================================
# PID Speed Controller
# ============================================================

MAX_THROTTLE = 1.0
MAX_BRAKE = 1.0


# ============================================================
# Camera Sensor
# ============================================================

CAMERA_WIDTH = 400
CAMERA_HEIGHT = 300
CAMERA_FOV = 90
CAMERA_SENSOR_TICK = 0.10
ENABLE_OPENCV_VISUALIZATION = False


# ============================================================
# Radar Sensor
# ============================================================

RADAR_HORIZONTAL_FOV = 35

RADAR_VERTICAL_FOV = 20

RADAR_RANGE = 20
RADAR_SENSOR_TICK = 0.10
RADAR_POINTS_PER_SECOND = 700


# ============================================================
# Collision
# ============================================================

COLLISION_HISTORY_LENGTH = 20


# ============================================================
# CNN Model
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = Path(
    os.environ.get(
        "CARLA_MODEL_PATH",
        BASE_DIR.parent / "models" / "checkpoints" / "best_model.keras",
    )
).expanduser()
IMAGE_WIDTH = 200
IMAGE_HEIGHT = 88

INPUT_SHAPE = (IMAGE_HEIGHT, IMAGE_WIDTH, 3)


# ============================================================
# Future Adaptive Cruise Control
# ============================================================

ACC_DISTANCE = 12.0

ACC_TIME_GAP = 1.5


# ============================================================
# Future Obstacle Avoidance
# ============================================================

EMERGENCY_BRAKE_DISTANCE = 4.0

OBSTACLE_DETECTION_DISTANCE = 15.0


# ============================================================
# Future Traffic Light Handling
# ============================================================

TRAFFIC_LIGHT_STOP_DISTANCE = 10.0


# ============================================================
# Future Pedestrian Handling
# ============================================================

PEDESTRIAN_STOP_DISTANCE = 8.0


# ============================================================
# Future Lane Change
# ============================================================

LANE_CHANGE_DISTANCE = 20.0


# ============================================================
# Logging
# ============================================================

ENABLE_DEBUG_PRINTS = False
DEMO_STATUS_INTERVAL_TICKS = 10

FOLLOW_DISTANCE = 12.0

ENABLE_BEHAVIOR_DEBUG = False

# ============================================================
# Front-radar following and emergency braking
# ============================================================

OBSTACLE_TRACK_TIMEOUT = 0.75
EMERGENCY_TTC_SECONDS = 2.5
CAUTION_TTC_SECONDS = 4.0
REACTION_TIME_SECONDS = 1.0
BRAKING_DECELERATION_MPS2 = 5.0
MINIMUM_OBSTACLE_GAP_M = 3.0
