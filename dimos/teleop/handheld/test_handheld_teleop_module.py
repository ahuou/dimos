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

from collections.abc import Callable, Iterator
import json
from pathlib import Path
import socket
import time
from typing import Any

import numpy as np
import pytest
from pytest_mock import MockerFixture

from dimos.memory.store.sqlite import SqliteStore
from dimos.msgs.geometry_msgs.Pose import Pose
from dimos.msgs.geometry_msgs.PoseStamped import PoseStamped
from dimos.msgs.sensor_msgs.JointState import JointState
from dimos.msgs.std_msgs.Float32 import Float32
from dimos.teleop.handheld.blueprints import teleop_handheld_piper
from dimos.teleop.handheld.handheld_teleop_module import HandheldTeleopModule
from dimos.teleop.handheld.playback import datagram
from dimos.utils.transform_utils import matrix_to_pose, pose_to_matrix

_NAMES = [f"arm/joint{i}" for i in range(1, 7)]
_REST = [-0.0576, -0.0349, 0.0279, -0.0593, 0.4782, 0.0768]  # the real arm folded
# One tracker message: the gripper 30 cm in front of the room's origin, its tip
# 50 deg down, jaws 35 mm apart.
_POSE = [0.3, 0.0, 0.2, 0.0, 0.4226183, 0.0, 0.9063078]
_MESSAGE = datagram(0.0, _POSE, 0.035)


def _wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def module(mocker: MockerFixture) -> Iterator[HandheldTeleopModule]:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    kwargs = next(
        a.kwargs
        for a in teleop_handheld_piper.solidify().blueprints
        if a.module is HandheldTeleopModule
    )
    module = HandheldTeleopModule(**{**kwargs, "port": port})
    for output in (module.cartesian_command, module.gripper_command):
        mocker.patch.object(output, "publish")
    # No transport here: the joint state is handed to the module below.
    mocker.patch.object(module.coordinator_joint_state, "subscribe", return_value=lambda: None)
    module.start()
    module._on_joint_state(JointState(name=_NAMES, position=_REST))
    try:
        yield module
    finally:
        module.stop()


def _send(module: HandheldTeleopModule, msg: dict[str, Any]) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.sendto(json.dumps(msg).encode(), ("127.0.0.1", module.config.port))


def _touch(module: HandheldTeleopModule) -> None:
    """Jaws closed for 0.6 s, a message every 30 ms."""
    for _ in range(20):
        _send(module, {**_MESSAGE, "gap": 0.005})
        time.sleep(0.03)


def test_nothing_is_sent_until_following_starts(module: HandheldTeleopModule) -> None:
    _send(module, _MESSAGE)

    assert _wait_until(lambda: module.get_status()["received"] == 1)
    assert module.get_status()["engaged"] is False
    module.cartesian_command.publish.assert_not_called()  # type: ignore[attr-defined]


def test_following_waits_for_the_touch(module: HandheldTeleopModule) -> None:
    module.start_handheld_following()
    for _ in range(20):
        _send(module, _MESSAGE)  # jaws open
        time.sleep(0.03)

    assert _wait_until(lambda: module.get_status()["received"] == 20)
    status = module.get_status()
    assert (status["waiting_for_touch"], status["engaged"]) == (True, False)
    module.cartesian_command.publish.assert_not_called()  # type: ignore[attr-defined]


def test_touch_engages_and_maps_onto_the_arms_table(module: HandheldTeleopModule) -> None:
    module.start_handheld_following()
    _touch(module)

    assert _wait_until(lambda: module.get_status()["engaged"])
    assert module.get_status()["waiting_for_touch"] is False
    # The touched tip lands on the blueprint's spot, on the table.
    tip = (module._mapping @ pose_to_matrix(Pose(*_POSE)))[:3, 3]
    np.testing.assert_allclose(tip[:2], [0.30, 0.0], atol=1e-9)
    assert tip[2] == pytest.approx(0.0, abs=0.01)


def test_following_sends_the_pose_then_goes_silent(
    module: HandheldTeleopModule,
) -> None:
    module.start_handheld_following()
    _touch(module)
    _send(module, {**_MESSAGE, "held": True})

    # After the touch the pose goes out every 20 ms, then, unchanged, no more.
    assert _wait_until(lambda: module.get_status().get("silent", False), timeout=10.0)
    status = module.get_status()
    assert (status["received"], status["engaged"]) == (21, True)
    assert module.cartesian_command.publish.call_count >= 10  # type: ignore[attr-defined]
    opening = module.gripper_command.publish.call_args.args[0].data  # type: ignore[attr-defined]
    assert opening == pytest.approx(0.005 / module.config.gripper_stroke_m)


def test_bad_datagrams_are_skipped(module: HandheldTeleopModule) -> None:
    module.start_handheld_following()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.sendto(b"\xffnot json", ("127.0.0.1", module.config.port))
    _send(module, {"pose": _POSE})  # keys missing
    _send(module, {**_MESSAGE, "pose": [0.3, 0.0]})
    _touch(module)

    assert _wait_until(lambda: module.get_status()["engaged"])
    assert module.get_status()["bad"] == 3
    assert _wait_until(lambda: module.cartesian_command.publish.called)  # type: ignore[attr-defined]


def test_stopping_ends_the_poses(module: HandheldTeleopModule) -> None:
    module.start_handheld_following()
    _touch(module)
    assert _wait_until(lambda: module.get_status()["engaged"])

    module.stop_handheld_following()
    assert _wait_until(lambda: not module.get_status()["engaged"])
    count = module.cartesian_command.publish.call_count  # type: ignore[attr-defined]
    time.sleep(0.1)

    assert module.cartesian_command.publish.call_count == count  # type: ignore[attr-defined]


def test_replay_moves_to_the_first_pose_then_plays_the_routine(
    module: HandheldTeleopModule, tmp_path: Path
) -> None:
    arm = module._arm_pose(module._joints)  # type: ignore[arg-type]
    # A 0.4 s routine starting 3 cm beside the arm (a 0.2 s move to its first pose),
    # in 5 mm steps: wider than the follower's step hold, so the last pose is reached.
    store = SqliteStore(path=str(tmp_path / "memory.db"))
    store.start()
    for i in range(21):
        pose = arm.copy()
        pose[1, 3] += 0.03 + 0.005 * i
        store.stream("cartesian_command", PoseStamped).append(
            PoseStamped(matrix_to_pose(pose)), ts=100.0 + 0.02 * i
        )
    store.stream("gripper_command", Float32).append(Float32(0.25), ts=100.0)
    store.stop()

    module.replay_routine(str(tmp_path / "memory.db"))

    assert module.get_status()["replaying"]
    assert _wait_until(lambda: not module.get_status()["replaying"])
    sent = module.cartesian_command.publish.call_args.args[0]  # type: ignore[attr-defined]
    assert sent.position.y == pytest.approx(arm[1, 3] + 0.13, abs=1e-5)
    assert module.gripper_command.publish.call_args.args[0].data == 0.25  # type: ignore[attr-defined]


def test_replay_refuses_a_recording_without_targets(
    module: HandheldTeleopModule, tmp_path: Path
) -> None:
    store = SqliteStore(path=str(tmp_path / "memory.db"))
    store.start()
    store.stream("gripper_command", Float32).append(Float32(0.25), ts=100.0)
    store.stop()

    reply = module.replay_routine(str(tmp_path / "memory.db"))

    assert reply.startswith("Not replaying:")
    assert module.get_status()["replaying"] is False
