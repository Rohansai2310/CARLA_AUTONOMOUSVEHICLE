from math import inf
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carla"))

from adaptive_cruise_control import AdaptiveCruiseControl
from perception.obstacle_detector import ObstacleDetector
from perception.obstacle_types import RadarDetection, ThreatLevel
from safety_metrics import SafetyMetrics


def radar(distance, velocity=0.0, azimuth=0.0, timestamp=1.0, sensor="front"):
    return RadarDetection(distance, velocity, azimuth, 0.0, timestamp, sensor)


class ObstacleDetectionTests(unittest.TestCase):
    def setUp(self):
        self.detector = ObstacleDetector(
            emergency_ttc=1.5,
            caution_ttc=4.0,
            minimum_gap=3.0,
        )

    def update(self, radar_items, speed=36.0, timestamp=1.0):
        return self.detector.update(radar_items, speed, timestamp)

    def test_radar_velocity_toward_sensor_produces_ttc(self):
        detection = radar(20.0, velocity=5.0)
        self.assertEqual(detection.closing_speed, 5.0)
        self.assertEqual(detection.time_to_collision, 4.0)

    def test_non_closing_obstacle_has_infinite_ttc(self):
        self.assertEqual(radar(10.0, velocity=-2.0).time_to_collision, inf)

    def test_safe_distance_increases_with_speed(self):
        self.assertGreater(self.detector.safe_distance(60), self.detector.safe_distance(20))

    def test_emergency_ttc_overrides_distance(self):
        assessment = self.update([radar(12.0, velocity=10.0)])
        self.assertEqual(assessment.level, ThreatLevel.EMERGENCY)
        self.assertTrue(assessment.emergency)

    def test_follow_when_inside_dynamic_safe_distance(self):
        assessment = self.update([radar(12.0, velocity=0.0)])
        self.assertEqual(assessment.level, ThreatLevel.FOLLOW)

    def test_clear_without_radar_range(self):
        assessment = self.update([])
        self.assertEqual(assessment.level, ThreatLevel.CLEAR)
        self.assertIsNone(assessment.primary)

    def test_stale_tracks_are_removed(self):
        self.update([radar(10.0)], timestamp=1.0)
        assessment = self.update([], timestamp=2.0)
        self.assertEqual(assessment.obstacles, [])

    def test_acc_emergency_returns_zero(self):
        assessment = self.update([radar(2.0)])
        acc = AdaptiveCruiseControl(desired_speed=20.0)
        self.assertEqual(acc.update(assessment, 20.0), 0.0)

    def test_safety_metrics_count_emergency_transition_once(self):
        detected = self.update([radar(2.0)])
        metrics = SafetyMetrics()
        metrics.update(detected, 5.0)
        metrics.update(detected, 7.0)
        summary = metrics.summary()
        self.assertEqual(summary["emergency_events"], 1)
        self.assertEqual(summary["average_perception_latency_ms"], 6.0)


if __name__ == "__main__":
    unittest.main()
