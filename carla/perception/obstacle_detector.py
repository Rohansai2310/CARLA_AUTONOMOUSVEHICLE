"""Radar/camera fusion, lightweight tracking, and collision-risk assessment."""

from math import inf

from perception.obstacle_types import (
    ObstacleAssessment,
    ThreatLevel,
    TrackedObstacle,
)


class ObstacleDetector:
    def __init__(
        self,
        track_timeout=0.75,
        emergency_ttc=1.5,
        caution_ttc=4.0,
        reaction_time=1.0,
        braking_deceleration=5.0,
        minimum_gap=3.0,
    ):
        self.track_timeout = track_timeout
        self.emergency_ttc = emergency_ttc
        self.caution_ttc = caution_ttc
        self.reaction_time = reaction_time
        self.braking_deceleration = braking_deceleration
        self.minimum_gap = minimum_gap
        self._tracks = {}
        self._next_track_id = 1

    def safe_distance(self, ego_speed_kmh):
        speed = max(0.0, ego_speed_kmh) / 3.6
        return self.minimum_gap + speed * self.reaction_time + speed ** 2 / (
            2.0 * self.braking_deceleration
        )

    def _match_track(self, class_name, distance, azimuth, sensor):
        candidates = [
            track for track in self._tracks.values()
            if track.sensor == sensor
            and (track.class_name == class_name or "unknown" in (track.class_name, class_name))
            and abs(track.distance - distance) <= 6.0
            and abs(track.azimuth - azimuth) <= 0.2
        ]
        return min(candidates, key=lambda track: abs(track.distance - distance), default=None)

    def update(self, radar_detections, ego_speed_kmh, timestamp):
        for track_id in [
            key for key, track in self._tracks.items()
            if timestamp - track.last_seen > self.track_timeout
        ]:
            del self._tracks[track_id]

        for radar in radar_detections:
            class_name = "unknown"
            confidence = radar.confidence
            distance = radar.distance
            velocity = radar.relative_velocity
            azimuth = radar.azimuth
            sensor = radar.sensor
            track = self._match_track(class_name, distance, azimuth, sensor)
            if track is None:
                track = TrackedObstacle(
                    track_id=self._next_track_id,
                    first_seen=timestamp,
                )
                self._tracks[track.track_id] = track
                self._next_track_id += 1
            else:
                track.hits += 1
            track.class_name = class_name if class_name != "unknown" else track.class_name
            track.confidence = confidence
            track.distance = distance
            track.relative_velocity = velocity
            track.azimuth = azimuth
            track.sensor = sensor
            track.last_seen = timestamp

        obstacles = sorted(self._tracks.values(), key=lambda item: item.distance)
        front = [item for item in obstacles if item.sensor == "front" and item.distance < inf]
        primary = min(front, key=lambda item: (item.time_to_collision, item.distance), default=None)
        safe_distance = self.safe_distance(ego_speed_kmh)
        level = ThreatLevel.CLEAR
        reason = "road clear"
        if primary is not None:
            ttc = primary.time_to_collision
            if primary.distance <= self.minimum_gap or ttc <= self.emergency_ttc:
                level = ThreatLevel.EMERGENCY
                reason = "minimum gap or emergency TTC reached"
            elif primary.distance <= safe_distance:
                level = ThreatLevel.FOLLOW
                reason = "obstacle inside safe following distance"
            elif ttc <= self.caution_ttc:
                level = ThreatLevel.CAUTION
                reason = "closing obstacle detected"

        return ObstacleAssessment(level, obstacles, primary, safe_distance, reason, timestamp)
