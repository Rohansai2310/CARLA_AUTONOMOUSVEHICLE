# CARLA Autonomous Vehicle

A modular autonomous-driving research prototype for CARLA 0.9.16. It plans a
route between user-selected points and controls an ego vehicle with CNN,
classical-vision and pure-pursuit steering, PID speed control, adaptive cruise
control, traffic-light handling, and radar-based emergency braking.

> This project is for simulation and education. It is not certified for real
> vehicles or public roads.

## Features

- Interactive or command-line source and destination selection.
- Global routing with CARLA's `GlobalRoutePlanner`.
- Confidence-aware fusion of CNN, lane-vision and pure-pursuit steering.
- PID longitudinal control and adaptive cruise-control speed targets.
- Front-radar tracking, dynamic safe distance and TTC-based emergency braking.
- Traffic-light, junction and collision handling.
- Repeatable stopped-lead braking/follow scenarios.
- Safety metrics, concise runtime telemetry and optional MP4 recording.
- Training and evaluation pipeline for the included steering model.

## Architecture

```mermaid
flowchart LR
    Camera[RGB camera] --> CNN[CNN steering]
    Camera --> Lane[Lane detection]
    Lane --> Vision[Vision steering]
    Route[Global route] --> PP[Pure pursuit]
    CNN --> Fusion[Steering fusion]
    Vision --> Fusion
    PP --> Fusion

    Radar[Front radar] --> Risk[Tracking + TTC]
    Rules[Traffic rules] --> Behavior[Behavior manager]
    Risk --> Behavior
    Risk --> ACC[Adaptive cruise control]
    ACC --> PID[PID speed controller]

    Behavior --> Fusion
    Fusion --> Control[VehicleControl]
    PID --> Control
    Control --> World[CARLA world]
```

Behavior priority:

```text
Emergency -> Red light -> Follow -> Caution -> Junction -> Cruise
```

More detail is available in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository layout

```text
.
├── carla/                       Runtime perception, planning and control
│   ├── run_carla.py             Main executable and control loop
│   ├── route_input.py           Interactive/CLI route selection
│   ├── route_planner.py         CARLA global route planning
│   ├── vehicle.py               Ego, lead and traffic actor lifecycle
│   ├── camera.py                RGB, radar and collision sensors
│   ├── controller.py            CNN inference and PID speed control
│   ├── behavior_manager.py      Driving-state priority
│   ├── adaptive_cruise_control.py
│   ├── perception/              Lane and radar perception
│   ├── steering/                Vision and steering fusion
│   └── localization/            CARLA pose/velocity wrappers
├── src/                         Model training and evaluation pipeline
├── models/checkpoints/          Included runtime steering checkpoint
├── tests/                       Unit tests for routing and control logic
└── docs/                        Technical documentation
```

Datasets, generated outputs, local environments and recordings are ignored by
Git.

## Quick start

### 1. Install CARLA 0.9.16

Download and extract the CARLA 0.9.16 package from the
[official release](https://github.com/carla-simulator/carla/releases/tag/0.9.16).
The simulator and Python client versions must match. CARLA 0.9.16 provides
Python wheels for Python 3.8 through 3.12; this project is verified with Python
3.12 on Linux.

Set `CARLA_ROOT` to the extracted directory. The runtime uses this to find the
navigation agents distributed with CARLA:

```bash
export CARLA_ROOT=/absolute/path/to/CARLA_0.9.16
```

You can set `CARLA_PYTHONAPI` instead if the `PythonAPI/carla` directory is in a
nonstandard location.

### 2. Clone the project and create the Python environment

```bash
git clone https://github.com/Rohansai2310/CARLA_AUTONOMOUSVEHICLE.git
cd CARLA_AUTONOMOUSVEHICLE

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

`requirements.txt` installs the matching CARLA 0.9.16 client. If that wheel is
not available for your platform, install the matching wheel supplied in
`$CARLA_ROOT/PythonAPI/carla/dist/` instead.

The trained steering checkpoint is included at
`models/checkpoints/best_model.keras`, so training is not required for the
first run.

### 3. Start CARLA

Linux:

```bash
"$CARLA_ROOT/CarlaUE4.sh"
```

Windows users can start `CarlaUE4.exe` from the extracted CARLA directory.

### 4. Verify the connection and drive

In a second terminal:

```bash
cd /path/to/CARLA_AUTONOMOUSVEHICLE
source .venv/bin/activate
export CARLA_ROOT=/absolute/path/to/CARLA_0.9.16

# Confirm the client can connect and list map spawn points
python3 carla/run_carla.py --list-points

# Choose source and destination interactively
python3 carla/run_carla.py
```

## Common commands

```bash
# Use spawn-point indices
python3 carla/run_carla.py --source 0 --destination 30

# Use CARLA world coordinates
python3 carla/run_carla.py \
  --source=-64.64,24.47,0.60 \
  --destination=-15.15,69.71,0.60

# Run without background traffic
python3 carla/run_carla.py --source 0 --destination 30 --traffic-count 0

# Record a chase-camera video (generated files are ignored by Git)
python3 carla/run_carla.py --source 0 --destination 30 \
  --traffic-count 0 --record-video outputs/recordings/route.mp4

# Controlled stopped-lead braking and resume scenario
python3 carla/run_carla.py --source 0 --destination 30 --braking-demo

# Connect to a remote or non-default CARLA server
python3 carla/run_carla.py --host 192.168.1.20 --port 2002
```

Run `python3 carla/run_carla.py --help` for every option. The full operating
guide is in [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

## Safety behavior

The radar pipeline tracks forward detections and assigns one of four levels:

| Level | Meaning | Response |
|---|---|---|
| `CLEAR` | No relevant forward risk | Normal target speed |
| `CAUTION` | Closing obstacle with low TTC | Reduce target speed |
| `FOLLOW` | Obstacle inside dynamic safe distance | Match or reduce speed |
| `EMERGENCY` | Minimum gap or emergency TTC reached | Full brake override |

Dynamic safe distance combines a standstill gap, reaction distance and
estimated braking distance. Radar estimates collision risk; it does not
classify the detected object.

## Training and evaluation

To train another model, place AgentHuman HDF5 files in:

```text
dataset/AgentHuman/SeqTrain/*.h5
dataset/AgentHuman/SeqVal/*.h5
```

Then run:

```bash
python3 src/train.py
python3 src/evaluate.py
python3 src/inference.py
```

Paths and hyperparameters are in `src/config.py`. See
[docs/ML_PIPELINE.md](docs/ML_PIPELINE.md) for the expected HDF5 structure and
model architecture.

## Tests

The unit tests do not require a running CARLA server:

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q carla src tests
```

## Current limitations

- Radar does not identify vehicles, pedestrians or static object types.
- Traffic-light handling uses CARLA simulator state, not camera recognition.
- Camera-based traffic-sign and traffic-light recognition is not implemented.
- Localization uses CARLA ground-truth pose and velocity.
- Automatic overtaking, lane-changing and pedestrian planning are not present.
- Controller gains and thresholds may need map- and scenario-specific tuning.
- OpenCV windows are disabled by default; MP4 recording works without them.
