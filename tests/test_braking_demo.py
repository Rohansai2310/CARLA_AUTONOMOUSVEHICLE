from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carla"))

from braking_demo import BrakingDemo, BrakingDemoStage
from perception.obstacle_types import ObstacleAssessment, ThreatLevel, TrackedObstacle


def assessment(level, distance=8.0):
    obstacle = TrackedObstacle(track_id=1, distance=distance)
    return ObstacleAssessment(level=level, obstacles=[obstacle], primary=obstacle)


class BrakingDemoTests(unittest.TestCase):
    def test_stopped_ego_holds_then_releases_lead(self):
        demo = BrakingDemo(hold_seconds=2.0, resume_seconds=3.0)
        following = assessment(ThreatLevel.FOLLOW)

        self.assertFalse(demo.update(10.0, 0.5, following))
        self.assertEqual(demo.stage, BrakingDemoStage.HOLD)
        self.assertFalse(demo.update(11.9, 0.0, following))
        self.assertTrue(demo.update(12.0, 0.0, following))
        self.assertEqual(demo.stage, BrakingDemoStage.RELEASED)

    def test_demo_completes_after_ego_resumes(self):
        demo = BrakingDemo(hold_seconds=0.0, resume_seconds=3.0)
        following = assessment(ThreatLevel.FOLLOW)
        demo.update(1.0, 0.0, following)
        demo.update(1.0, 0.0, following)
        self.assertFalse(demo.update(3.9, 5.0, following))
        demo.update(4.0, 5.0, following)
        self.assertEqual(demo.stage, BrakingDemoStage.COMPLETE)


if __name__ == "__main__":
    unittest.main()
