# CARLA Autonomous Vehicle

CARLA 0.9.16 driving stack with manual route selection, CNN/vision/pure-pursuit
steering, adaptive cruise control, and front-radar emergency braking.

## Setup

Install Python dependencies and start the CARLA server before running the stack:

```bash
python3 -m pip install -r requirements.txt
python3 carla/run_carla.py
```

## Route selection

```bash
python3 carla/run_carla.py --list-points
python3 carla/run_carla.py --source 0 --destination 30
python3 carla/run_carla.py --source=10.0,20.0,1.0 --destination=80.0,-10.0,1.0
```

With no route arguments, the program lists available points and prompts for a
source and destination.

The front radar adjusts following speed and applies a full brake when the
minimum gap or emergency time-to-collision threshold is reached. The vehicle
does not create test obstacles or automatically overtake.

## Tests

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q carla src tests
```

This project targets simulation research. The driving and emergency-braking
behavior is not certified or suitable for deployment on public roads.

OpenCV visualization is disabled by default because Qt-backed windows can crash
in headless or incomplete desktop environments. Set
`ENABLE_OPENCV_VISUALIZATION = True` in `carla/config.py` only when a working
desktop display and Qt/fontconfig installation are available. The CARLA camera,
radar, and control pipeline continue running while visualization is off.
The default dependency is therefore `opencv-python-headless`, which contains
the image-processing functions without Qt GUI libraries.

The artificial lead vehicle is also disabled by default. Enable
`SPAWN_LEAD_VEHICLE` only for explicit following and emergency-braking tests.
