from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carla"))

from behavior_manager import BehaviorState
from steering.steering_fusion import SteeringFusion


class SteeringFusionStabilityTests(unittest.TestCase):
    def test_output_is_rate_limited_when_source_changes(self):
        fusion = SteeringFusion(smoothing_alpha=1.0, max_steer_delta=0.08)

        first = fusion.fuse(0.8, 0.8, 0.8, 1.0, BehaviorState.CRUISE)
        second = fusion.fuse(-0.8, -0.8, -0.8, 1.0, BehaviorState.CRUISE)

        self.assertAlmostEqual(first["steer"], 0.08)
        self.assertAlmostEqual(second["steer"], 0.0)

    def test_low_confidence_vision_is_not_used(self):
        fusion = SteeringFusion(smoothing_alpha=1.0, max_steer_delta=1.0)

        result = fusion.fuse(0.2, -1.0, 0.4, 0.2, BehaviorState.CRUISE)

        self.assertEqual(result["source"], "CNN+PP")
        self.assertAlmostEqual(result["steer"], 0.36)

    def test_emergency_stops_and_clears_steering_memory(self):
        fusion = SteeringFusion(smoothing_alpha=1.0, max_steer_delta=1.0)
        fusion.fuse(0.7, 0.7, 0.7, 1.0, BehaviorState.CRUISE)

        stopped = fusion.fuse(0.7, 0.7, 0.7, 1.0, BehaviorState.EMERGENCY)

        self.assertEqual(stopped["steer"], 0.0)
        self.assertEqual(stopped["source"], "STOP")
        self.assertEqual(fusion.previous_steer, 0.0)


if __name__ == "__main__":
    unittest.main()
