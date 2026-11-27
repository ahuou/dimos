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

from dimos.robot.manipulators.piper.config import make_piper_model_config
from dimos.teleop.handheld.blueprints import teleop_handheld_piper
from dimos.teleop.handheld.guard import FloorReachGuard, tool_shape
from dimos.teleop.handheld.handheld_teleop_module import (
    HandheldTeleopConfig,
    HandheldTeleopModule,
    make_guard,
)

# Two shape points, 4 cm below and above the target frame's origin.
_SHAPE = np.array([[0.0, 0.0, -0.04, 1.0], [0.0, 0.0, 0.04, 1.0]])
_TIP = np.array([0.1, 0.0, 0.0, 1.0])  # 10 cm along the target's x


def _at(x: float, y: float, z: float) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = [x, y, z]
    return pose


def test_target_inside_the_guard_is_unchanged() -> None:
    result = FloorReachGuard(_SHAPE, _TIP, 0.0, 0.5)(_at(0.2, 0.0, 0.1))

    np.testing.assert_allclose(result.target, _at(0.2, 0.0, 0.1))
    assert not result.floor_hit
    assert not result.reach_hit


def test_floor_lifts_the_lowest_point_onto_the_floor() -> None:
    result = FloorReachGuard(_SHAPE, _TIP, -0.012, 0.5)(_at(0.2, 0.0, 0.0))

    assert result.floor_hit
    assert result.target[2, 3] == pytest.approx(0.028)


def test_reach_pulls_the_tool_point_back_onto_the_sphere() -> None:
    result = FloorReachGuard(_SHAPE, _TIP, -1.0, 0.5)(_at(0.5, 0.0, 0.0))

    assert result.reach_hit
    np.testing.assert_allclose((result.target @ _TIP)[:3], [0.5, 0.0, 0.0])


def test_floor_has_the_last_word_over_reach() -> None:
    result = FloorReachGuard(_SHAPE, _TIP, 0.0, 0.5)(_at(0.6, 0.0, 0.0))

    assert result.reach_hit
    assert result.floor_hit
    assert result.target[2, 3] == pytest.approx(0.04)


def test_piper_shape_comes_from_its_collision_meshes() -> None:
    model = make_piper_model_config(robot="arm")
    links = ["link5", "link6", "flange_link", "gripper_base", "gripper_link1", "gripper_link2"]

    shape = tool_shape(model, "gripper_base", links, "arm/joint6")

    lowest, highest = shape[:, :3].min(axis=0), shape[:, :3].max(axis=0)
    # The open fingers end 13.8 cm out along z; the body is 16.4 cm wide across the
    # jaws (y); the wrist reaches 11.9 cm back. Swept by the wrist roll, the wrist
    # reaches 4.2 cm out along x (3.0 cm unturned).
    assert highest[2] == pytest.approx(0.138, abs=1e-3)
    assert (lowest[1], highest[1]) == pytest.approx((-0.082, 0.082), abs=1e-3)
    assert lowest[2] == pytest.approx(-0.119, abs=1e-3)
    assert highest[0] == pytest.approx(0.042, abs=1e-3)


def test_extra_points_join_the_shape() -> None:
    kwargs = next(
        a.kwargs
        for a in teleop_handheld_piper.solidify().blueprints
        if a.module is HandheldTeleopModule
    )
    box = [[x, y, z] for x in (-0.03, -0.085) for y in (-0.05, 0.05) for z in (-0.04, 0.10)]

    plain = make_guard(HandheldTeleopConfig(**kwargs))
    with_box = make_guard(HandheldTeleopConfig(**kwargs, extra_guard_points=box))

    assert len(with_box.shape) == len(plain.shape) + 8
    assert with_box.shape[:, 0].min() == pytest.approx(-0.085)
