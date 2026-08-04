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

    def __init__(self):

        self.max_difference = 0.35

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
            return {
                "steer": 0.0,
                "source": "STOP",
                "cnn_difference": None,
                "vision_difference": None,
            }
        if behavior_state == BehaviorState.CAUTION:
            behavior_state = BehaviorState.CRUISE
        if behavior_state == BehaviorState.JUNCTION:
            return {
                "steer": float(np.clip(pp_steer, -1.0, 1.0)),
                "source": "PURE_PURSUIT",
                "cnn_difference": abs(cnn_steer - pp_steer),
                "vision_difference": (
                    abs(vision_steer - pp_steer)
                    if vision_steer is not None
                    else None
                ),
            }

        # Vision unavailable
        if vision_steer is None or lane_confidence < 0.5:

            final = (cnn_steer + pp_steer) / 2.0

            source = "CNN+PP"

            final = np.clip(final, -1.0, 1.0)

            return {
                "steer": float(final),
                "source": source,
                "cnn_difference": abs(cnn_steer - pp_steer),
                "vision_difference": None,
            }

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

            vision_weight = 0.3 * lane_confidence
            remaining = 1.0 - vision_weight

            cnn_weight = remaining / 2.0
            pp_weight = remaining / 2.0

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

                vision_steer

                +

                pp_steer

            ) / 2.0

            source = "VISION+PP"

        # ---------------------------------------
        # Vision disagrees
        # ---------------------------------------

        elif vision_diff >= self.max_difference:

            final = (

                cnn_steer

                +

                pp_steer

            ) / 2.0

            source = "CNN+PP"

        # ---------------------------------------

        else:

            final = pp_steer

            source = "PURE_PURSUIT"

        final = np.clip(

            final,

            -1.0,

            1.0,

        )

        return {

            "steer": float(final),

            "source": source,

            "cnn_difference": cnn_diff,

            "vision_difference": vision_diff,

        }
