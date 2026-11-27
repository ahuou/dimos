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

from dimos.control.connection.mock_joint_connection import MockJointConnection
from dimos.core.coordination.blueprint_config.parser import BlueprintConfigParser
from dimos.robot.manipulators.piper.config import PIPER_FOLDED_JOINTS
from dimos.robot.manipulators.piper.connection import PiperConfig, PiperConnection
from dimos.teleop.handheld.blueprints import teleop_handheld_piper


def test_real_arm_starts_and_stops_folded() -> None:
    blueprint = teleop_handheld_piper.solidify()
    parsed = BlueprintConfigParser(blueprint).parse(
        environ={}, overrides={"piperconnection": {"can_port": "can0"}}
    )
    (arm,) = [atom for atom in blueprint.blueprints if atom.module is PiperConnection]

    driver = PiperConfig.model_validate(parsed.module_kwargs(arm.name))

    assert driver.home == tuple(PIPER_FOLDED_JOINTS)


def test_mock_arm_starts_folded() -> None:
    blueprint = teleop_handheld_piper.solidify(choices={"arm": "mock"})
    (arm,) = [atom for atom in blueprint.blueprints if atom.module is MockJointConnection]

    positions = arm.kwargs["initial_positions"]

    assert [positions[f"arm/joint{i}"] for i in range(1, 7)] == PIPER_FOLDED_JOINTS
    assert positions["arm/gripper"] == 0.0
