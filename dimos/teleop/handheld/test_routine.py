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

from pathlib import Path

import numpy as np
import pytest

from dimos.memory.store.sqlite import SqliteStore
from dimos.msgs.geometry_msgs.PoseStamped import PoseStamped
from dimos.msgs.std_msgs.Float32 import Float32
from dimos.teleop.handheld.routine import load_recording, make_routine
from dimos.utils.transform_utils import matrix_to_pose


def _at_x(x: float) -> np.ndarray:
    pose = np.eye(4)
    pose[0, 3] = x
    return pose


# Poses every 20 ms for 1 s, 5 s still, 1 s more; the jaw closes during the still time.
_TIMES = [*np.arange(0.0, 1.0, 0.02), *np.arange(6.0, 7.0, 0.02)]
_POSES = [(t, _at_x(t)) for t in _TIMES]
_JAWS = [(float(t), 1.0 if t < 2.98 else 0.0) for t in np.arange(0.0, 7.0, 0.05)]


def test_still_time_is_cut_out() -> None:
    routine = make_routine(_POSES, [(0.0, 1.0)], last_s=0.0, speed=1.0)

    # Twice 0.98 s of movement, and the 5 s between counts as one still gap.
    assert routine.duration == pytest.approx(0.98 + 0.1 + 0.98)
    assert routine.at(1.0)[0][0, 3] == pytest.approx(0.98)
    assert routine.at(1.09)[0][0, 3] == pytest.approx(6.0)


def test_a_jaw_change_is_movement() -> None:
    routine = make_routine(_POSES, _JAWS, last_s=0.0, speed=1.0)

    # The jaw closes at 3.0 s, between two still gaps of 0.1 s each.
    assert routine.at(1.05)[1] == 1.0
    assert routine.at(1.11)[1] == 0.0
    assert routine.at(1.19)[0][0, 3] == pytest.approx(6.0)


def test_last_seconds_of_movement_and_speed() -> None:
    routine = make_routine(_POSES, _JAWS, last_s=1.55, speed=0.5)

    # 2.16 s of movement in all: it starts at 0.61 s, with the pose and jaw then.
    pose, jaw = routine.at(0.0)
    assert pose[0, 3] == pytest.approx(0.60)
    assert jaw == 1.0
    assert routine.duration == pytest.approx(1.55 / 0.5)


def test_loads_a_recording(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    store = SqliteStore(path=str(path))
    store.start()
    for t, pose in _POSES[:3]:
        store.stream("cartesian_command", PoseStamped).append(
            PoseStamped(matrix_to_pose(pose)), ts=100.0 + t
        )
    store.stream("gripper_command", Float32).append(Float32(0.5), ts=100.0)
    store.stop()

    poses, jaws = load_recording(str(path))

    assert [t for t, _ in poses] == pytest.approx([100.0, 100.02, 100.04])
    assert poses[2][1][0, 3] == pytest.approx(0.04)
    assert jaws == [(100.0, 0.5)]
