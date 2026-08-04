"""
vision_controller.py

Computes steering using lane information.

Inputs:
    lane_center
    lane_angle
    lane_confidence
    image_width

Output:
    steering [-1,1]
"""

import numpy as np


class VisionController:

    def __init__(self):

        # Lane center contribution
        self.k_center = 0.7

        # Lane angle contribution
        self.k_angle = 0.3

        # Low-pass filter
        self.alpha = 0.3

        self.previous = 0.0

    def compute_steering(
        self,
        lane_center,
        lane_angle,
        lane_confidence,
        image_width,
    ):

        # Lane not detected
        if lane_center is None:
            return None

        # Low confidence
        if lane_confidence < 0.5:
            return None

        image_center = image_width / 2.0

        # Normalize lateral error
        center_error = (lane_center - image_center) / image_center

        # Normalize lane angle
        angle_error = lane_angle / 45.0
        angle_error = np.clip(angle_error, -1.0, 1.0)

        # Combine both
        steer = (
            self.k_center * center_error
            +
            self.k_angle * angle_error
        )

        # Limit steering
        steer = np.clip(steer, -1.0, 1.0)

        # Low-pass filter
        steer = (
            self.alpha * steer
            +
            (1 - self.alpha) * self.previous
        )

        self.previous = steer

        return float(np.clip(steer, -1.0, 1.0))