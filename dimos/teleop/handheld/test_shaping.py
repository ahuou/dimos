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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dimos.teleop.handheld.guard import FloorReachGuard
from dimos.teleop.handheld.shaping import (
    CATCH_MPS,
    DRIFT_POSES,
    TOUCH_S,
    Follower,
    Gap,
    Glide,
    Sender,
    Touch,
    is_jump,
    reach_share,
    table_mapping,
)

# The arm's target frame (base frame), fingers (z) along +x, 0.1 m up.
_START = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.1], [0, 0, 0, 1]])
_TOOL_POINT = np.array([0.0, 0.0, 0.1375, 1.0])  # the fingertips, along the target's z


def _moved(pose: np.ndarray, dx: float = 0.0, dz: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    out = pose.copy()
    out[:3, 3] += [dx, 0.0, dz]
    out[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ out[:3, :3]
    return out


def _open_guard() -> FloorReachGuard:
    """A guard that never acts on the poses used here."""
    return FloorReachGuard(np.array([[0.0, 0.0, 0.0, 1.0]]), _TOOL_POINT, -10.0, 10.0)


def _follower(glide_hz: float = 0.0, guard: FloorReachGuard | None = None) -> Follower:
    """A follower whose first pose is where it starts: nothing to catch up with."""
    follower = Follower(_START, guard or _open_guard(), glide_hz, now=0.0)
    follower.on_pose(_START, still=False, now=0.0)
    return follower


def _tool(yaw_deg: float, pitch_deg: float, position: list[float]) -> np.ndarray:
    """A tool pose: fingers (x) turned by yaw, tipped down by pitch."""
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("ZY", [yaw_deg, pitch_deg], degrees=True).as_matrix()
    out[:3, 3] = position
    return out


@pytest.mark.parametrize("pitch_deg", [50.0, 89.0])
def test_table_mapping_puts_the_touch_on_the_spot_facing_forward(pitch_deg: float) -> None:
    touch = _tool(120.0, pitch_deg, [1.0, 2.0, -1.5])
    spot = np.array([0.19, 0.0, 0.0])

    mapping = table_mapping(touch, spot)
    lifted = mapping @ _tool(120.0, pitch_deg, [1.0, 2.0, -1.4])

    np.testing.assert_allclose((mapping @ touch)[:3, 3], spot, atol=1e-12)
    np.testing.assert_allclose(lifted[:3, 3], [0.19, 0.0, 0.1], atol=1e-12)
    # Same tilt, the heading turned to the arm's forward (x).
    np.testing.assert_allclose(
        (mapping @ touch)[:3, :3], _tool(0.0, pitch_deg, [0, 0, 0])[:3, :3], atol=1e-9
    )


def test_touch_needs_the_jaws_closed_for_half_a_second() -> None:
    touch = Touch()
    tool = _tool(0.0, 50.0, [0.3, 0.0, 0.0])
    times = [i / 30 for i in range(60)]
    # Jaws closed, opened at 0.3 s, closed again from 0.4 s; poses missing up to 0.6 s.
    found = [
        touch.on_message(tool if t > 0.6 else None, 0.035 if 0.3 <= t < 0.4 else 0.005, t)
        for t in times
    ]

    first = next(i for i, f in enumerate(found) if f is not None)
    assert times[first] == pytest.approx(0.4 + TOUCH_S, abs=1 / 30)
    np.testing.assert_allclose(found[first], tool)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("distance_m", "dt_s", "jump"),
    [(0.05, 0.033, False), (0.10, 0.033, True), (0.19, 1.0, False), (0.25, 1.0, True)],
)
def test_is_jump(distance_m: float, dt_s: float, jump: bool) -> None:
    assert is_jump(distance_m, dt_s) is jump


def test_reach_share_grows_from_near_to_far() -> None:
    assert [reach_share(np.array([r, 0.0, 0.0])) for r in (0.2, 0.4, 0.6)] == pytest.approx(
        [0.0, 0.5, 1.0]
    )


def test_gap_shrinks_to_closed() -> None:
    gap = Gap.between(_moved(_START, dx=0.2, yaw_deg=30.0), _START)

    half = gap.shrunk(0.1, np.radians(15.0))

    assert np.linalg.norm(half.shift) == pytest.approx(0.1)
    assert np.degrees(np.linalg.norm(half.turn)) == pytest.approx(15.0)
    np.testing.assert_allclose(gap.applied(_START), _moved(_START, dx=0.2, yaw_deg=30.0))
    assert half.shrunk(1.0, 1.0).closed()


def test_glide_reaches_a_step_without_overshoot() -> None:
    glide = Glide(_START)
    goal = _moved(_START, dx=0.01)
    xs = []
    for _ in range(100):
        glide.step(goal, 0.01, 4.0)
        xs.append(glide.pose[0, 3])

    assert max(xs) <= 0.01
    assert xs[-1] == pytest.approx(0.01, abs=1e-4)
    # A critically damped spring's step response: 1 - (1 + w t) exp(-w t).
    wt = 2.0 * np.pi * 4.0 * 0.08
    assert xs[7] == pytest.approx(0.01 * (1.0 - (1.0 + wt) * np.exp(-wt)), rel=0.06)


def test_still_gate_freezes_the_target_until_the_pose_stays_off() -> None:
    follower = _follower()
    wobble = [_moved(_START, dx=d) for d in (0.005, -0.004, 0.006)]
    for i, pose in enumerate(wobble):
        follower.on_pose(pose, still=True, now=0.03 * (i + 1))
    frozen = follower.output(0.1)
    off = _moved(_START, dx=0.02)
    outputs = []
    for i in range(DRIFT_POSES):
        follower.on_pose(off, still=True, now=0.1 + 0.03 * (i + 1))
        outputs.append(follower.output(0.1 + 0.03 * (i + 1))[0, 3])

    np.testing.assert_allclose(frozen, _START)
    assert outputs[:-1] == pytest.approx([0.0] * (DRIFT_POSES - 1))
    assert outputs[-1] == pytest.approx(0.02)


def test_step_threshold_ignores_small_moves_near_the_base() -> None:
    follower = _follower()
    follower.on_pose(_moved(_START, dx=0.002), still=False, now=0.03)
    small = follower.output(0.03)[0, 3]
    follower.on_pose(_moved(_START, dx=0.005), still=False, now=0.06)
    big = follower.output(0.06)[0, 3]

    assert (small, big) == pytest.approx((0.0, 0.005))
    assert follower.counts.held == 1


def test_jump_is_ignored() -> None:
    follower = _follower()
    follower.on_pose(_moved(_START, dx=0.15), still=False, now=0.033)

    assert follower.counts.jumps == 1
    np.testing.assert_allclose(follower.output(0.04), _START)


def test_pause_closes_the_gap_while_the_hand_moves() -> None:
    follower = _follower()
    follower.output(1.2)
    paused = follower.paused
    # The gripper comes back 30 cm away, moving on at 1 m/s, a pose every 20 ms.
    xs, t = [], 1.3
    for i in range(150):
        t = 1.3 + 0.02 * i
        follower.on_pose(_moved(_START, dx=0.3 + (t - 1.3)), still=False, now=t)
        xs.append(follower.output(t)[0, 3])
    hand = 0.3 + (t - 1.3)

    assert paused
    assert follower.counts.pauses == 1
    assert xs[0] == pytest.approx(0.0)  # no jump when following resumes
    # 30 cm at 15 cm/s: 2 s after resuming the target is on the hand again.
    closed_at = next(i for i, x in enumerate(xs) if x == pytest.approx(0.3 + 0.02 * i))
    assert 0.02 * closed_at == pytest.approx(0.3 / CATCH_MPS, abs=0.03)
    assert xs[-1] == pytest.approx(hand)


def test_guard_acts_on_the_arm_frame_target() -> None:
    # The arm's fingertips start 0.1 m up; the floor stops them 0.05 m up.
    floor = FloorReachGuard(np.array([_TOOL_POINT]), _TOOL_POINT, 0.05, 10.0)
    follower = _follower(guard=floor)
    for i, dz in enumerate((-0.03, -0.07, -0.09)):
        follower.on_pose(_moved(_START, dz=dz), still=False, now=0.03 * (i + 1))
    target = follower.output(0.09)

    assert (target @ _TOOL_POINT)[2] == pytest.approx(0.05)
    assert follower.counts.floor == 2


def test_touch_needs_the_tip_down() -> None:
    touch = Touch()
    level = _tool(0.0, 20.0, [0.3, 0.0, 0.0])

    assert all(touch.on_message(level, 0.005, i / 30) is None for i in range(60))


def _session(start: np.ndarray, silences: int, glide_hz: float) -> list[np.ndarray]:
    """The poses a Sender sends for one fixed touch and gripper path, the arm's
    target frame at ``start`` at the touch, the gripper held still ``silences``
    times. A message every 1/30 s, a send every 20 ms."""
    mapping = table_mapping(_tool(30.0, 55.0, [1.0, 2.0, 0.0]), np.array([0.3, 0.0, 0.0]))
    end = _tool(30.0, 50.0, [1.05, 2.0, 0.12])
    # Still at the end for 4 s (the catch-up from start closes), then each silence:
    # 10 cm up and back at 1 cm a message, then still for 0.5 s.
    path = [(end, True)] * 120
    for _ in range(silences):
        path += [(_moved(end, dz=0.01 * min(i, 20 - i)), False) for i in range(1, 21)]
        path += [(end, True)] * 15
    path += [(_moved(end, dz=0.01 * min(i, 20 - i)), False) for i in range(1, 21)]
    path += [(end, True)] * 90
    sender = Sender(Follower(start, _open_guard(), glide_hz, now=0.0), now=0.0)
    sent, k = [], 0
    for tick in range(int(len(path) / 30 / 0.02)):
        now = 0.02 * tick
        while k < len(path) and k / 30 <= now:
            tool, still = path[k]
            sender.follower.on_pose(mapping @ tool, still, k / 30)
            k += 1
        pose = sender.pose_to_send(now)
        if pose is not None:
            sent.append(pose)
    return sent


# Gliding, the target goes silent within UNCHANGED_M a send of where it settles.
@pytest.mark.parametrize(("glide_hz", "atol"), [(0.0, 1e-9), (4.0, 1e-5)])
def test_target_depends_only_on_the_touch_and_the_gripper(glide_hz: float, atol: float) -> None:
    # The arm anywhere at the touch, silent 0, 1 or 10 times: the same target sent.
    reference = _session(_START, 0, glide_hz)[-1]
    for start in (_moved(_START, dz=0.15), _moved(_START, dx=-0.2, yaw_deg=40.0)):
        for silences in (0, 1, 10):
            np.testing.assert_allclose(
                _session(start, silences, glide_hz)[-1], reference, atol=atol
            )
    mapping = table_mapping(_tool(30.0, 55.0, [1.0, 2.0, 0.0]), np.array([0.3, 0.0, 0.0]))
    np.testing.assert_allclose(reference, mapping @ _tool(30.0, 50.0, [1.05, 2.0, 0.12]), atol=atol)
