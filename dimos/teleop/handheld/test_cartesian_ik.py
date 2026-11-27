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

"""The module's shaping into dimos's own cartesian_ik task, with the blueprint's
settings, on a mock arm (the measured joints are the commanded ones). Time is
simulated: the 100 Hz tick and the pose every 20 ms, as in the running stack."""

import numpy as np
from scipy.spatial.transform import Rotation

from dimos.control.coordinator import ControlCoordinator
from dimos.control.task import CoordinatorState, JointStateSnapshot
from dimos.control.tasks.cartesian_ik_task.cartesian_ik_task import create_task
from dimos.control.tasks.pose_target_ik import PinkPoseTargetSolver, PoseTargetIKTaskConfig
from dimos.msgs.geometry_msgs.Pose import Pose
from dimos.msgs.geometry_msgs.PoseStamped import PoseStamped
from dimos.msgs.sensor_msgs.JointState import JointState
from dimos.robot.manipulators.piper.config import PIPER_FOLDED_JOINTS
from dimos.teleop.handheld.blueprints import teleop_handheld_piper
from dimos.teleop.handheld.handheld_teleop_module import (
    PUBLISH_PERIOD_S,
    HandheldTeleopConfig,
    HandheldTeleopModule,
    make_guard,
)
from dimos.teleop.handheld.playback import handheld_session
from dimos.teleop.handheld.shaping import Follower, Sender, Touch, table_mapping
from dimos.utils.transform_utils import matrix_to_pose, pose_to_matrix

# The real Piper folded at rest: joints 2 and 3 up to 0.035 rad past their limits.
_REST = [-0.0576, -0.0349, 0.0279, -0.0593, 0.4782, 0.0768]
_TICK_S = 0.01


def test_from_the_folded_rest_the_task_follows_the_touch_and_a_move() -> None:
    """The playback's touch, lift and first move (7.5 s): at the folded rest the
    task once refused every tick."""
    blueprint = teleop_handheld_piper.solidify()
    config = HandheldTeleopConfig(
        **next(a.kwargs for a in blueprint.blueprints if a.module is HandheldTeleopModule)
    )
    coordinator = next(a for a in blueprint.blueprints if issubclass(a.module, ControlCoordinator))
    task = create_task(next(t for t in coordinator.kwargs["tasks"] if t.type == "cartesian_ik"))
    names = list(config.robot_model.joint_names)
    kinematics = PinkPoseTargetSolver(
        PoseTargetIKTaskConfig(
            joint_names=names, robot_model=config.robot_model, target_frames=("fingertips",)
        )
    )
    guard = make_guard(config)
    tool_to_target = pose_to_matrix(Pose(*config.tool_to_target))
    spot = np.array([*config.touch_spot_xy, config.table_z])
    messages = [m for m in handheld_session() if m["t"] < 7.5]

    def fingertips(q: dict[str, float]) -> np.ndarray:
        joints = JointState(name=names, position=[q[n] for n in names])
        return pose_to_matrix(kinematics.frame_poses(joints, ["fingertips"])["fingertips"])

    q = dict(zip(names, _REST, strict=True))
    touch, sender, mapping, sent = Touch(), None, np.eye(4), np.eye(4)
    refused, k, on_table = 0, 0, np.inf
    for tick in range(round(7.5 / _TICK_S)):
        now = tick * _TICK_S
        while k < len(messages) and messages[k]["t"] <= now:
            tool = pose_to_matrix(Pose(*messages[k]["pose"]))
            touched = touch.on_message(tool, messages[k]["gap"], now) if sender is None else None
            if touched is not None:
                mapping = table_mapping(touched, spot)
                sender = Sender(Follower(fingertips(q), guard, config.glide_hz, now), now)
            if sender is not None:
                sender.follower.on_pose(mapping @ tool @ tool_to_target, False, now)
            k += 1
        if sender is None:
            continue
        if tick % round(PUBLISH_PERIOD_S / _TICK_S) == 0:
            out = sender.pose_to_send(now)
            if out is not None:
                task.on_cartesian_command(PoseStamped(matrix_to_pose(out)), now)
                sent = out
        state = CoordinatorState(
            joints=JointStateSnapshot(joint_positions=dict(q)), t_now=now, dt=_TICK_S
        )
        active = task.is_active()
        command = task.compute(state)
        if command is None:
            refused += active and not sender.silent
            continue
        assert command.positions is not None
        q.update(zip(command.joint_names, command.positions, strict=True))
        if now < 2.5:  # the tip still down on the operator's table
            on_table = min(on_table, float(np.linalg.norm(fingertips(q)[:3, 3] - spot)))

    assert sender is not None
    assert refused == 0
    assert on_table < 0.01  # the fingertips reached the arm's table
    assert np.linalg.norm(fingertips(q)[:3, 3] - sent[:3, 3]) < 0.02


def test_an_unreachable_orientation_keeps_the_fingertips() -> None:
    """Fingers level and turned 55 deg sideways, 20 cm up: the wrist cannot turn
    that far, so the angle gives way and the fingertips stay (the stock costs on
    the fingertips left them 24 cm off)."""
    blueprint = teleop_handheld_piper.solidify()
    coordinator = next(a for a in blueprint.blueprints if issubclass(a.module, ControlCoordinator))
    task_config = next(t for t in coordinator.kwargs["tasks"] if t.type == "cartesian_ik")
    task = create_task(task_config)
    model = task_config.params["robot_model"]
    names = list(model.joint_names)
    target = pose_to_matrix(
        Pose(0.30, 0.0, 0.20, *Rotation.from_euler("ZY", [55, 90], degrees=True).as_quat())
    )
    q = dict(zip(names, PIPER_FOLDED_JOINTS, strict=True))
    for tick in range(300):
        task.on_cartesian_command(PoseStamped(matrix_to_pose(target)), tick * _TICK_S)
        state = CoordinatorState(
            joints=JointStateSnapshot(joint_positions=dict(q)), t_now=tick * _TICK_S, dt=_TICK_S
        )
        command = task.compute(state)
        assert command is not None and command.positions is not None
        q.update(zip(command.joint_names, command.positions, strict=True))
    kinematics = PinkPoseTargetSolver(
        PoseTargetIKTaskConfig(joint_names=names, robot_model=model, target_frames=("fingertips",))
    )
    joints = JointState(name=names, position=[q[n] for n in names])
    arm = pose_to_matrix(kinematics.frame_poses(joints, ["fingertips"])["fingertips"])
    turn = Rotation.from_matrix(target[:3, :3].T @ arm[:3, :3]).magnitude()
    assert np.linalg.norm(arm[:3, 3] - target[:3, 3]) < 0.03
    assert np.degrees(turn) > 15.0
