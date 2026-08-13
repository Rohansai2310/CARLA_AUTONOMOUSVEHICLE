"""
steering_fusion.py

Combines steering commands from

1. CNN
2. Vision Controller
3. Pure Pursuit

Produces one final steering command.
"""

import numpy as np
from behavior_manager import BehaviorState


class SteeringFusion:

    def __init__(
        self,
        max_difference=0.35,
        smoothing_alpha=0.35,
        max_steer_delta=0.08,
        route_weight=0.80,
    ):
        self.max_difference = max_difference
        self.smoothing_alpha = smoothing_alpha
        self.max_steer_delta = max_steer_delta
        self.route_weight = route_weight
        self.previous_steer = 0.0

    def reset(self):
        self.previous_steer = 0.0

    def _stabilize(self, requested_steer):
        """Smooth the selected fusion output and limit tick-to-tick changes."""
        requested_steer = float(np.clip(requested_steer, -1.0, 1.0))
        filtered = (
            self.smoothing_alpha * requested_steer
            + (1.0 - self.smoothing_alpha) * self.previous_steer
        )
        delta = np.clip(
            filtered - self.previous_steer,
            -self.max_steer_delta,
            self.max_steer_delta,
        )
        self.previous_steer = float(
            np.clip(self.previous_steer + delta, -1.0, 1.0)
        )
        return self.previous_steer

    def _result(self, steer, source, cnn_difference, vision_difference):
        return {
            "steer": self._stabilize(steer),
            "source": source,
            "cnn_difference": cnn_difference,
            "vision_difference": vision_difference,
        }

    def fuse(

        self,

        cnn_steer,

        vision_steer,

        pp_steer,

        lane_confidence,

        behavior_state,

    ):
        if behavior_state in (
            BehaviorState.STOP,
            BehaviorState.STOP_AT_RED,
            BehaviorState.EMERGENCY,
        ):
            # A stopped vehicle does not need steering memory. Resetting here
            # also prevents a stale turn command when driving resumes.
            self.reset()
            return {
                "steer": 0.0,
                "source": "STOP",
                "cnn_difference": None,
                "vision_difference": None,
            }
        if behavior_state == BehaviorState.CAUTION:
            behavior_state = BehaviorState.CRUISE
        if behavior_state == BehaviorState.JUNCTION:
            return self._result(
                pp_steer,
                "PURE_PURSUIT",
                abs(cnn_steer - pp_steer),
                (
                    abs(vision_steer - pp_steer)
                    if vision_steer is not None
                    else None
                ),
            )

        # Vision unavailable
        if vision_steer is None or lane_confidence < 0.5:

            # The planned route is the stable lane-centre reference. CNN is a
            # correction here, not an equal vote, because weak lane evidence
            # must not allow a learned bias to pull the car across markings.
            final = (
                self.route_weight * pp_steer
                + (1.0 - self.route_weight) * cnn_steer
            )

            source = "CNN+PP"

            return self._result(
                final, source, abs(cnn_steer - pp_steer), None
            )

        cnn_diff = abs(cnn_steer - pp_steer)
        vision_diff = abs(vision_steer - pp_steer)

        # ---------------------------------------
        # All controllers agree
        # ---------------------------------------

        if (

            cnn_diff < self.max_difference

            and

            vision_diff < self.max_difference

        ):

            vision_weight = 0.15 * lane_confidence
            pp_weight = 0.60
            cnn_weight = 1.0 - pp_weight - vision_weight

            final = (

                cnn_weight * cnn_steer

                +

                vision_weight * vision_steer

                +

                pp_weight * pp_steer

            )

            source = "FUSED"

        # ---------------------------------------
        # CNN disagrees
        # ---------------------------------------

        elif cnn_diff >= self.max_difference:

            final = (
                self.route_weight * pp_steer
                + (1.0 - self.route_weight) * vision_steer
            )

            source = "VISION+PP"

        # ---------------------------------------
        # Vision disagrees
        # ---------------------------------------

        elif vision_diff >= self.max_difference:

            final = (
                self.route_weight * pp_steer
                + (1.0 - self.route_weight) * cnn_steer
            )

            source = "CNN+PP"

        # ---------------------------------------

        else:

            final = pp_steer

            source = "PURE_PURSUIT"

        return self._result(final, source, cnn_diff, vision_diff)
