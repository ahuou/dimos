# Copyright 2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shaping of the handheld gripper's poses into the arm's target, in the tool's space.

dimos smooths and bounds the arm's motion in joint space only. The pieces here act
before that, on the tracked pose. Their numbers were measured on recorded sessions
of a Piper and a hand-held gripper tracked by a camera at 30 poses a second.

Vocabulary:
    tool pose: the tracker's pose of the gripper's tool point (the middle of the
        fingertips; x along the fingers, z out of the gripper's top) in its room
        frame, whose z is up (the tracker places its first wall tag upright).
    touch: the gripper's tip put down on the operator's table, jaws closed.
    mapping: the move from the room frame to the arm's base frame that the touch
        fixes; it turns only about the vertical, so heights and tilts carry over.
    pose: a 4 x 4 transform of the arm's target frame (the Piper's fingertips) as
        carried by the handheld gripper, mapped into the arm's base frame.
    still: the tracker's camera gyro is quiet; the gripper lies on something.
    reach share: 0 near the base, 1 at full reach; noise grows with reach.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from dimos.teleop.handheld.guard import FloorReachGuard

Matrix = NDArray[np.float64]

# Lying still, the tracked pose wanders by 2 to 3.6 mm RMS (10.6 mm worst, 0.5 deg),
# and the real arm followed every bit of it. While the gyro is quiet the target is
# held, unless the pose stays this far off it for DRIFT_POSES poses in a row (a
# move too slow and smooth for the gyro).
HOLD_M, HOLD_DEG = 0.008, 1.2
DRIFT_POSES = 5
# While moving, a pose closer than one step to the target changes nothing. A
# hand-held pose wanders by 2 to 4 mm at rest, and at full reach the same wander
# moves the joints more, so the step grows with reach: with the tool over 42 cm out,
# 56 % of the targets sent just reversed the one before, by 7.8 mm typically.
STEP_NEAR_M, STEP_NEAR_DEG = 0.003, 0.5
STEP_FAR_M, STEP_FAR_DEG = 0.010, 1.2
# Reach share: 0 up to NEAR_M from the base, 1 at FAR_M (tool point distances).
NEAR_M, FAR_M = 0.30, 0.50
# A pose further than JUMP_M + HAND_MPS x (time since the last one used) from the
# last one used is ignored, and one further than JUMP_MAX_M always. With two anchors
# in view 99.9 % of hand speeds were under 2.0 m/s, 99 % under 1.3 m/s. At 30 poses a
# second the threshold is 3 cm + 1.5 m/s x 33 ms = 8 cm: it lets through the 5 to
# 8 cm jumps the tracker makes when it loses an anchor, and catches the larger ones
# (single-tag flips of 10 cm and more) and gross outliers. JUMP_MAX_M caps it after a
# gap: once, after half a second without poses, a pose 85 cm off was accepted.
JUMP_M, HAND_MPS, JUMP_MAX_M = 0.03, 1.5, 0.20
# No usable pose for this long is a pause: unusable poses lasted at most 0.57 s in a
# three-minute session. A gripper moved meanwhile is caught up with, not jumped to:
# the gap between the last target and the new pose closes at this speed, on top of
# the gripper's own motion, so it lasts gap / speed however fast the gripper moves.
# The 1 s and the catch-up speeds are chosen, not measured.
PAUSE_S = 1.0
CATCH_MPS, CATCH_DPS = 0.15, 45.0
# At full reach the glide follows at this share of its frequency (twice as soft):
# tracked positions are noisier there (6 mm typical against 4 mm near the base).
GLIDE_FAR = 0.5
# A pose that has moved less than this since the last one sent counts as unchanged,
# and once it has been unchanged this long none is sent (see Sender).
UNCHANGED_M, UNCHANGED_DEG = 1e-5, 0.006
SILENT_AFTER_S = 0.2
# The touch: the jaws closed (under TOUCH_GAP_M) for TOUCH_S, messages less than
# TOUCH_S apart, with the fingers at least TIP_DOWN_DEG below level. The gyro is not
# used: hand-held, it is rarely quiet. The arm touches its table tip-down (40 deg or
# more below level) from 5 cm out, but with its fingers within 20 deg of level only
# from about 44 cm out. A tracker session of ordinary following had two jaw
# closures of 0.5 s with the fingers level, in the air.
TOUCH_GAP_M, TOUCH_S, TIP_DOWN_DEG = 0.012, 0.5, 40.0
# The fingers' horizontal direction gives the heading at the touch, unless they point
# within this of straight down; then the gripper's top does.
VERTICAL_DEG = 15.0
# Longest step the glide integrates in one go, and its inner step (s).
_GLIDE_MAX_DT_S, _GLIDE_SUBSTEP_S = 0.05, 0.005


class Touch:
    """Waits for the touch in the tracker's messages."""

    def __init__(self) -> None:
        self._since: float | None = None  # when the jaws closed
        self._last = -np.inf
        self._poses: list[Matrix] = []

    def on_message(self, tool: Matrix | None, gap: float | None, now: float) -> Matrix | None:
        """Take one message: its tool pose (None if missing or held) and jaw opening
        (None if unseen). Returns the touch once complete: the last tool pose, tip
        down, moved to the middle position of all those since the jaws closed."""
        opened = gap is not None and gap >= TOUCH_GAP_M
        if opened or now - self._last >= TOUCH_S:
            self._since = None
        self._last = now
        if self._since is None:
            if gap is None or opened:
                return None
            self._since, self._poses = now, []
        if tool is not None:
            self._poses.append(tool)
        if now - self._since < TOUCH_S or not self._poses:
            return None
        if -self._poses[-1][2, 0] < np.sin(np.radians(TIP_DOWN_DEG)):
            return None
        touch = self._poses[-1].copy()
        touch[:3, 3] = np.median([p[:3, 3] for p in self._poses], axis=0)
        return touch


def table_mapping(touch: Matrix, spot: NDArray[np.float64]) -> Matrix:
    """The mapping fixed by ``touch`` (a tool pose): turned about the vertical so the
    gripper's heading becomes the arm's forward (its base's x), and shifted so the
    touched point lands on ``spot`` (base frame)."""
    fingers, top = touch[:3, 0], touch[:3, 2]
    # Held straight down, the fingers have no heading; the top then faces where the
    # fingers would point tilted up a little (for a gripper not rolled).
    vertical = np.degrees(np.arccos(min(abs(fingers[2]), 1.0))) < VERTICAL_DEG
    heading = top if vertical else fingers
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("z", -np.arctan2(heading[1], heading[0])).as_matrix()
    out[:3, 3] = spot - out[:3, :3] @ touch[:3, 3]
    return out


def reach_share(tool_position: NDArray[np.float64]) -> float:
    return float(np.clip((np.linalg.norm(tool_position) - NEAR_M) / (FAR_M - NEAR_M), 0.0, 1.0))


def is_jump(distance_m: float, dt_s: float) -> bool:
    return distance_m > min(JUMP_M + HAND_MPS * dt_s, JUMP_MAX_M)


def offset(a: Matrix, b: Matrix) -> tuple[float, float]:
    """How far pose ``b`` is from pose ``a``: (m, deg)."""
    turn = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3])
    return float(np.linalg.norm(b[:3, 3] - a[:3, 3])), float(np.degrees(turn.magnitude()))


@dataclass(frozen=True)
class Gap:
    """What still separates the target from the pose after a pause: a shift (m) and
    a turn (rotation vector, rad), both in the arm's base frame."""

    shift: NDArray[np.float64]
    turn: NDArray[np.float64]

    @classmethod
    def between(cls, target: Matrix, pose: Matrix) -> Gap:
        turn = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()
        return cls(target[:3, 3] - pose[:3, 3], turn)

    def shrunk(self, by_m: float, by_rad: float) -> Gap:
        return Gap(_shortened(self.shift, by_m), _shortened(self.turn, by_rad))

    def closed(self) -> bool:
        return not (self.shift.any() or self.turn.any())

    def applied(self, pose: Matrix) -> Matrix:
        """``pose`` moved by the gap: the target while catching up."""
        out = np.eye(4)
        out[:3, :3] = Rotation.from_rotvec(self.turn).as_matrix() @ pose[:3, :3]
        out[:3, 3] = pose[:3, 3] + self.shift
        return out


def _shortened(vector: NDArray[np.float64], by: float) -> NDArray[np.float64]:
    """``vector`` made ``by`` shorter, down to zero."""
    length = float(np.linalg.norm(vector))
    return vector * (max(length - by, 0.0) / length) if length > 0.0 else vector


class Glide:
    """A pose that follows a goal like a planned move: a critically damped spring on
    position and rotation, so its speed never jumps and a single noisy pose cannot
    make it reverse. Behind a steadily moving goal it trails by 1 / (pi x hz) s
    (80 ms at 4 Hz). On the real arm without it, 20 % of the targets sent reversed
    the one before, 5.5 times a second.
    """

    def __init__(self, pose: Matrix) -> None:
        self.pose = pose.copy()
        self._velocity = np.zeros(3)  # m/s
        self._turn_rate = np.zeros(3)  # rad/s, in the pose's own axes

    def step(self, goal: Matrix, dt: float, hz: float) -> None:
        w = 2.0 * np.pi * hz
        dt = min(dt, _GLIDE_MAX_DT_S)
        n = max(1, int(np.ceil(dt / _GLIDE_SUBSTEP_S)))
        h = dt / n
        for _ in range(n):
            error = goal[:3, 3] - self.pose[:3, 3]
            self._velocity += (w**2 * error - 2.0 * w * self._velocity) * h
            self.pose[:3, 3] += self._velocity * h
            turn = Rotation.from_matrix(self.pose[:3, :3].T @ goal[:3, :3]).as_rotvec()
            self._turn_rate += (w**2 * turn - 2.0 * w * self._turn_rate) * h
            self.pose[:3, :3] = (
                self.pose[:3, :3] @ Rotation.from_rotvec(self._turn_rate * h).as_matrix()
            )


@dataclass
class _Counts:
    jumps: int = 0  # poses ignored as jumps
    held: int = 0  # poses that left the target where it was
    pauses: int = 0
    floor: int = 0  # targets the floor moved up
    reach: int = 0  # targets the reach limit pulled back


class Follower:
    """Turns one following session's poses into the arm's targets.

    It starts at ``start``, the arm's target frame at the touch, as if paused: the
    first pose is caught up with, not jumped to. ``glide_hz`` 0 is no glide.
    """

    def __init__(self, start: Matrix, guard: FloorReachGuard, glide_hz: float, now: float) -> None:
        self.counts = _Counts()
        self.paused = True
        self._guard = guard
        self._glide_hz = glide_hz
        self._target = start.copy()
        self._glide = Glide(self._target) if glide_hz > 0 else None
        self._last_position = self._target[:3, 3].copy()
        self._last_time = now
        self._output_time = now
        self._gap: Gap | None = None  # set while catching up after a pause
        self._drift = 0

    def on_pose(self, pose: Matrix | None, still: bool, now: float) -> None:
        """Take one tracker message: its pose (None if missing or held) and gyro."""
        self._check_pause(now)
        if pose is None:
            return
        dt = now - self._last_time
        if self.paused:
            self.paused = False
            self._gap = Gap.between(self._target, pose)
            dt = 0.0
        elif is_jump(float(np.linalg.norm(pose[:3, 3] - self._last_position)), dt):
            self.counts.jumps += 1
            return
        self._last_position, self._last_time = pose[:3, 3].copy(), now
        if self._gap is not None:
            self._gap = self._gap.shrunk(CATCH_MPS * dt, np.radians(CATCH_DPS) * dt)
            self._target = self._guarded(self._gap.applied(pose))
            if self._gap.closed():
                self._gap = None
            return
        pose = self._guarded(pose)
        distance, angle = offset(self._target, pose)
        if still:
            self._drift = self._drift + 1 if distance > HOLD_M or angle > HOLD_DEG else 0
            hold = self._drift < DRIFT_POSES
        else:
            k = self._reach_share(pose)
            hold = distance < STEP_NEAR_M + k * (STEP_FAR_M - STEP_NEAR_M) and angle < (
                STEP_NEAR_DEG + k * (STEP_FAR_DEG - STEP_NEAR_DEG)
            )
        if hold:
            self.counts.held += 1
        else:
            self._target = pose
            self._drift = 0

    @property
    def catching_up(self) -> bool:
        """From the start, and after a pause, until the gap to the poses is closed."""
        return self.paused or self._gap is not None

    def output(self, now: float) -> Matrix:
        """The pose to send now. Call it at least every 50 ms while following."""
        self._check_pause(now)
        dt, self._output_time = now - self._output_time, now
        if self._glide is None:
            return self._target.copy()
        hz = self._glide_hz * (1.0 - (1.0 - GLIDE_FAR) * self._reach_share(self._target))
        self._glide.step(self._target, dt, hz)
        return self._glide.pose.copy()

    def _check_pause(self, now: float) -> None:
        if not self.paused and now - self._last_time > PAUSE_S:
            self.paused = True
            self.counts.pauses += 1

    def _reach_share(self, pose: Matrix) -> float:
        return reach_share((pose @ self._guard.tool_point)[:3])

    def _guarded(self, pose: Matrix) -> Matrix:
        result = self._guard(pose)
        self.counts.floor += result.floor_hit
        self.counts.reach += result.reach_hit
        return result.target


class Sender:
    """What to send in one following session: the follower's poses, and none while
    they stay unchanged.

    Sent the same target again and again, cartesian_ik's solver keeps working on what
    it cannot reach exactly, and the wrist creeps (joints 4 and 6 drift apart).
    Silent, cartesian_ik lets go after its timeout and the arm holds still; the next
    pose sent is a target like any other.
    """

    def __init__(self, follower: Follower, now: float) -> None:
        self.follower = follower
        self.silent = False
        self._last_sent = follower.output(now)
        self._unchanged_since = now

    def pose_to_send(self, now: float) -> Matrix | None:
        """The pose to send now, or None for silence. Call it at least every 50 ms."""
        pose = self.follower.output(now)
        distance, angle = offset(self._last_sent, pose)
        if distance > UNCHANGED_M or angle > UNCHANGED_DEG:
            self._unchanged_since = now
        elif now - self._unchanged_since > SILENT_AFTER_S:
            self.silent = True
            return None
        self.silent = False
        self._last_sent = pose
        return pose
