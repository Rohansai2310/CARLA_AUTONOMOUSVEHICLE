"""Small in-memory safety/perception metrics summary for each CARLA run."""

from math import inf


class SafetyMetrics:
    def __init__(self):
        self.frames = 0
        self.collisions = 0
        self.minimum_separation = inf
        self.emergency_events = 0
        self.unclassified_emergency_events = 0
        self._emergency_active = False
        self.perception_latency_ms = []
        self.destination_completed = False

    def update(self, assessment, latency_ms):
        self.frames += 1
        self.perception_latency_ms.append(latency_ms)
        if assessment.primary is not None:
            self.minimum_separation = min(
                self.minimum_separation, assessment.primary.distance
            )
        if assessment.emergency and not self._emergency_active:
            self.emergency_events += 1
            if assessment.primary is None or assessment.primary.class_name == "unknown":
                self.unclassified_emergency_events += 1
        self._emergency_active = assessment.emergency

    def record_collision(self):
        self.collisions += 1

    def record_destination_completed(self):
        self.destination_completed = True

    @staticmethod
    def _average(values):
        return sum(values) / len(values) if values else None

    def summary(self):
        minimum = None if self.minimum_separation == inf else self.minimum_separation
        return {
            "frames": self.frames,
            "collisions": self.collisions,
            "minimum_separation_m": minimum,
            "emergency_events": self.emergency_events,
            "unclassified_emergency_events": self.unclassified_emergency_events,
            "destination_completed": self.destination_completed,
            "average_perception_latency_ms": self._average(self.perception_latency_ms),
        }

    def print_summary(self):
        print("\n========== SAFETY METRICS ==========")
        for key, value in self.summary().items():
            print(f"{key:32}: {value}")
        print("====================================")
