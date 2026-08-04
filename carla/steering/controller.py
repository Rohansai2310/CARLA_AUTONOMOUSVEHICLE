"""
controller.py

Final low-level vehicle controller.

Receives:
    steering
    throttle
    brake

Produces:
    carla.VehicleControl
"""

import carla


class Controller:

    def __init__(self):

        pass

    def get_control(

        self,

        steering,

        throttle,

        brake=0.0,

    ):

        steering = max(-1.0, min(1.0, steering))
        throttle = max(0.0, min(1.0, throttle))
        brake = max(0.0, min(1.0, brake))

        return carla.VehicleControl(

            throttle=throttle,

            steer=steering,

            brake=brake,

        )