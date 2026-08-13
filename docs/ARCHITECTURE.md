# Architecture

## 1. Design objective

The project is a closed-loop autonomous-driving prototype. Every simulation
tick collects sensor and simulator state, estimates the driving situation,
chooses a behavior, calculates steering and speed commands, applies a
`carla.VehicleControl`, and observes the next world state.

The implementation deliberately combines learned and deterministic methods:

- The CNN supplies a learned steering estimate from image appearance.
- Classical vision supplies an explainable lane-center estimate.
- Pure pursuit anchors the vehicle to the planned road route.
- Radar and traffic-rule information can override normal driving for safety.

## 2. Runtime data flow

```mermaid
sequenceDiagram
    participant W as CARLA World
    participant S as Sensors
    participant P as Perception
    participant B as Behavior
    participant C as Controllers
    participant V as Ego Vehicle

    W->>S: RGB frame, radar cloud, collision event
    S->>P: Frame + structured radar detections
    P->>P: Lane geometry + radar tracks + threat level
    W->>B: Traffic-light state, speed limit, waypoint context
    P->>B: Obstacle assessment
    B->>C: CRUISE/JUNCTION/FOLLOW/CAUTION/STOP/EMERGENCY
    C->>C: CNN + vision + pure-pursuit fusion
    C->>C: ACC target + PID throttle/brake
    C->>V: carla.VehicleControl
    V->>W: Updated motion
```

## 3. Route selection and planning

`route_input.py` accepts either:

- An index into `map.get_spawn_points()`; or
- CARLA `x,y,z` world coordinates.

Coordinates are validated, projected onto a driving lane and rejected when
they are too far from a valid road. Source and destination must be at least one
metre apart. `route_planner.py` then uses CARLA's `GlobalRoutePlanner` to trace
the route as waypoint/road-option pairs.

## 4. Sensors and localization

### RGB camera

The forward RGB camera produces `400×300` frames at a configured 0.10-second
sensor interval. CARLA's BGRA buffer is converted to contiguous RGB data for
the lane detector and CNN.

### Front radar

The radar reports polar detections. The manager filters ground-like and
off-axis points, keeps the nearest return per angular bin and exposes structured
`RadarDetection` objects. CARLA defines positive radar velocity as movement
toward the sensor, so positive velocity is treated as closing speed.

### Collision sensor

Any collision creates an immediate full-brake command and terminates the run.

### Localization

The localization wrappers read CARLA's actor location, rotation and velocity.
These are simulator ground truth, not noisy GNSS/IMU sensor models.

## 5. Perception

### Lane detection

The classical lane pipeline performs:

1. RGB-to-grayscale conversion.
2. Gaussian blur.
3. Canny edge detection.
4. Trapezoidal region-of-interest masking.
5. Probabilistic Hough-line extraction.
6. Left/right line filtering by slope.
7. Lane-center estimation and exponential smoothing.

It outputs lane center, lane angle and confidence. Confidence is highest when
both lane boundaries are present and lower when only one side is available.

### Radar tracking and risk

Radar points are associated across frames by sensor, distance and azimuth.
Tracks expire after `OBSTACLE_TRACK_TIMEOUT`. For the primary forward track:

```text
closing_speed = max(0, radar_relative_velocity)
TTC = distance / closing_speed
```

When closing speed is near zero, TTC is treated as infinite.

Dynamic safe distance uses:

```text
safe_distance = minimum_gap
              + speed × reaction_time
              + speed² / (2 × braking_deceleration)
```

Threat evaluation produces `CLEAR`, `CAUTION`, `FOLLOW` or `EMERGENCY`.

## 6. Behavior manager

The manager applies strict priority:

1. `EMERGENCY`: radar emergency or emergency-vehicle flag.
2. `STOP_AT_RED`: CARLA reports a red traffic light for the ego actor.
3. `FOLLOW`: obstacle assessment or legacy radar distance requires following.
4. `CAUTION`: closing threat that is not yet inside the safe gap.
5. `JUNCTION`: current or look-ahead waypoint is a junction.
6. `CRUISE`: normal driving.

An empty route produces `STOP`.

## 7. Lateral control

### CNN steering

The CNN consumes a normalized `200×88×3` RGB image and predicts one steering
value. An EMA and rate limiter reduce frame-to-frame jitter.

### Vision steering

The vision controller combines normalized lane-center error and lane-angle
error. It returns no command when confidence is below 0.5.

### Pure pursuit

Pure pursuit selects a look-ahead waypoint and converts the waypoint position
into vehicle-local coordinates. Curvature is converted to normalized CARLA
steering.

### Steering fusion

Pure pursuit is the route anchor:

- Junction: pure pursuit only.
- Low-confidence/missing vision: 80% pure pursuit, 20% CNN.
- All controllers agree: 60% pure pursuit plus confidence-weighted vision and
  CNN contributions.
- CNN disagreement: 80% pure pursuit, 20% vision.
- Vision disagreement: 80% pure pursuit, 20% CNN.
- Stop/red/emergency: steering is zero and steering memory is cleared.

The selected result passes through a final EMA and per-tick rate limiter.

## 8. Longitudinal control and overrides

Adaptive cruise control converts threat level into a target speed. A PID
controller converts target-speed error into mutually exclusive throttle or
brake. Safety overrides execute after normal control calculation:

- Emergency obstacle: full brake.
- Red light: full brake.
- Stop or emergency behavior: full brake.
- Collision: full brake and terminate.

This order prevents normal steering or PID output from bypassing a safety stop.

## 9. Metrics and recording

`SafetyMetrics` records frames, collisions, minimum radar separation,
emergency transitions, unclassified emergency events, average perception
latency and destination completion.

`RecordingCameraManager` attaches a 1280×720 chase camera, overlays run status,
and writes MP4 footage independently of OpenCV GUI windows.
