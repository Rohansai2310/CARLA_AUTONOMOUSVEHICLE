"""Repeatable stopped-lead-vehicle demonstration state machine."""

from enum import Enum

from perception.obstacle_types import ThreatLevel


class BrakingDemoStage(Enum):
    APPROACH = 0
    HOLD = 1
    RELEASED = 2
    COMPLETE = 3


class BrakingDemo:
    def __init__(self, hold_seconds=2.0, resume_seconds=8.0):
        self.hold_seconds = hold_seconds
        self.resume_seconds = resume_seconds
        self.stage = BrakingDemoStage.APPROACH
        self.stage_started = None

    def update(self, timestamp, ego_speed_kmh, assessment):
        """Return True exactly when the stopped lead vehicle should be released."""
        release_lead = False
        if self.stage == BrakingDemoStage.APPROACH:
            stopped_for_obstacle = (
                assessment.primary is not None
                and assessment.level in (ThreatLevel.FOLLOW, ThreatLevel.EMERGENCY)
                and ego_speed_kmh <= 1.5
            )
            if stopped_for_obstacle:
                self.stage = BrakingDemoStage.HOLD
                self.stage_started = timestamp

        elif self.stage == BrakingDemoStage.HOLD:
            if timestamp - self.stage_started >= self.hold_seconds:
                self.stage = BrakingDemoStage.RELEASED
                self.stage_started = timestamp
                release_lead = True

        elif self.stage == BrakingDemoStage.RELEASED:
            if (
                timestamp - self.stage_started >= self.resume_seconds
                and ego_speed_kmh >= 3.0
            ):
                self.stage = BrakingDemoStage.COMPLETE

        return release_lead

    def status(self, assessment, ego_speed_kmh):
        distance = (
            f"{assessment.primary.distance:.1f}m"
            if assessment.primary is not None else "clear"
        )
        if self.stage == BrakingDemoStage.APPROACH:
            action = "APPROACHING STOPPED LEAD"
        elif self.stage == BrakingDemoStage.HOLD:
            action = "EGO BRAKED"
        elif self.stage == BrakingDemoStage.RELEASED:
            action = "LEAD MOVING | EGO RESUMING"
        else:
            action = "BRAKING DEMO COMPLETE"
        return (
            f"{action} | {distance} | {assessment.level.name} | "
            f"{ego_speed_kmh:.1f}km/h"
        )
