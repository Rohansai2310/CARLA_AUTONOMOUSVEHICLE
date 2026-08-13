# Setup and User Guide

## 1. Prepare CARLA

Install CARLA 0.9.16 and confirm that the simulator launches successfully. The
PythonAPI version must match the simulator version.

Set the extracted CARLA directory before running the client:

```bash
export CARLA_ROOT=/absolute/path/to/CARLA_0.9.16
```

The runtime uses this to locate CARLA's `PythonAPI/carla/agents` package. Set
`CARLA_PYTHONAPI` directly if that directory is stored elsewhere.

Start CARLA in one terminal. Use the launch command supplied by your CARLA
installation, for example:

```bash
./CarlaUE4.sh
```

## 2. Prepare Python

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

The repository includes the trained steering model at:

```text
models/checkpoints/best_model.keras
```

Set `CARLA_MODEL_PATH` to use a different compatible checkpoint. Training
datasets and generated outputs are intentionally ignored because they can be
large.

## 3. Select a route

### Interactive mode

```bash
python3 carla/run_carla.py
```

The program prints available spawn points with index, coordinates, road ID and
lane ID. At each prompt:

- Enter an index such as `0`.
- Enter coordinates such as `-64.64,24.47,0.60`.
- Press Enter to accept the configured default.
- Enter `list` to display the points again.

Review the route summary and enter `y` to start.

### Non-interactive mode

```bash
python3 carla/run_carla.py --source 0 --destination 30
```

Negative coordinates are safest with the `--option=value` syntax:

```bash
python3 carla/run_carla.py \
  --source=-64.64,24.47,0.60 \
  --destination=-15.15,69.71,0.60
```

### List points without driving

```bash
python3 carla/run_carla.py --list-points
```

## 4. Runtime options

| Option | Description |
|---|---|
| `--source` | Spawn index or `x,y,z` source |
| `--destination` | Spawn index or `x,y,z` destination |
| `--list-points` | Print valid spawn points and exit |
| `--traffic-count N` | Override background traffic count |
| `--record-video PATH` | Save a 1280×720 third-person MP4 |
| `--host HOST` | CARLA server host; default `127.0.0.1` |
| `--port PORT` | CARLA RPC port; default `2000` |
| `--braking-demo` | Spawn a stopped lead, brake, release it and record resume |
| `--demo-lead-distance M` | Initial braking-demo lead distance; default 20 m |
| `--follow-demo` | Stop behind a lead vehicle, resume, and continue to the destination |
| `--demo-stop-duration S` | Time to remain stopped before the lead moves; default 3 seconds |
| `--demo-lead-speed KMH` | Lead speed after release; default 15 km/h |

For repeatable route demonstrations, use little or no traffic:

```bash
python3 carla/run_carla.py --source 0 --destination 30 \
  --traffic-count 0 --record-video outputs/recordings/route.mp4
```

For a repeatable radar-braking scenario:

```bash
python3 carla/run_carla.py --source 0 --destination 30 --braking-demo
```

The demo automatically records `outputs/recordings/braking_demo.mp4`, holds a
lead vehicle stationary until the ego brakes, releases the lead vehicle, records
the ego resuming and ends the clip.

## 5. Configuration

Runtime settings are centralized in `carla/config.py`.

Important settings include:

- Ego and destination defaults.
- Traffic count and spacing.
- Target speed.
- Camera and radar properties.
- Steering-fusion weights and smoothing.
- Radar TTC, reaction time, braking deceleration and minimum gap.
- Debug-print and visualization switches.

`ENABLE_OPENCV_VISUALIZATION` is false by default. Keep it disabled on headless
machines or systems with incomplete Qt/font installations. Video recording does
not require OpenCV windows.

Set `SPAWN_LEAD_VEHICLE = True` only for controlled following/braking tests.

## 6. Reading runtime output

A normal status line looks like:

```text
[DRIVE] 42.5% | 35.1 m remaining | 17.8 km/h | CRUISE | steering=FUSED | throttle=0.12 brake=0.00
```

Fields show route progress, straight-line distance to the destination, speed,
behavior, selected steering source and pedal commands.

At shutdown, the safety summary reports:

- Number of processed frames.
- Collision count.
- Minimum radar separation.
- Emergency event count.
- Unclassified emergency count.
- Average perception latency.
- Whether the destination was completed.

## 7. Troubleshooting

### CARLA connection timeout

- Confirm the simulator is running.
- Confirm `--port` matches the server RPC port.
- Confirm the map has finished loading.

### `ModuleNotFoundError: carla`

- Activate `.venv` and install `requirements.txt`.
- Confirm `CARLA_ROOT` points to the extracted CARLA 0.9.16 directory.
- Use the Python version supported by the CARLA PythonAPI package.

### Model not found

Place the trained model at:

```text
models/checkpoints/best_model.keras
```

### Qt font warnings or segmentation fault

- Keep `ENABLE_OPENCV_VISUALIZATION = False`.
- Use `opencv-python-headless` from `requirements.txt`.
- Record with `--record-video` instead of `cv2.imshow`.

### Ego vehicle cannot spawn

The selected point may be occupied. Choose another source, reduce background
traffic or restart the CARLA world.

### Empty route

Choose two points on connected roads. Custom coordinates must project onto
driving lanes and cannot be the same point.

### Vehicle behaves differently between runs

- Use `--traffic-count 0` for repeatability.
- Keep the same source, destination, map and CARLA settings.
- Confirm the same model checkpoint and configuration values are used.
