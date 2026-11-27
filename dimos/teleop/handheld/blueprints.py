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

"""Handheld-gripper teleop blueprints."""

from dimos.control.coordinator import TaskConfig
from dimos.core.coordination.blueprints import autoconnect
from dimos.manipulation.planning.kinematics.config import PinkKinematicsConfig
from dimos.robot.manipulators.common.topics import CARTESIAN_IK_TASK_NAME
from dimos.robot.manipulators.piper.blueprints.basic import (
    PIPER_ARM_JOINTS,
    SIMULATED,
    piper_arm,
    piper_declaration,
    piper_remaps,
)
from dimos.robot.manipulators.piper.blueprints.teleop import PiperPoseCoordinator
from dimos.robot.manipulators.piper.config import (
    PIPER_FOLDED_JOINTS,
    PIPER_GRIPPER_STROKE_M,
    make_piper_model_config,
)
from dimos.teleop.handheld.handheld_teleop_module import HandheldTeleopModule

# cartesian_ik moves the Piper's fingertips: a frame 13.75 cm out along gripper_base's
# z (the fingers), the distance from gripper_base to the middle of the fingertips in
# the Piper's model. The tracker's tool point is the fingertips' middle, its x along
# them.
_PIPER_TOOL_TO_TARGET = [0.0, 0.0, 0.0, 0.0, 0.7071068, 0.0, 0.7071068]

_MODEL = make_piper_model_config(robot="arm")
_MODEL = _MODEL.model_copy(
    update={
        "model": _MODEL.model.with_fixed_frame("fingertips", "gripper_base", xyz=(0, 0, 0.1375))
    }
)

# The module goes silent 0.2 s after its target stops changing, and 0.12 s later
# the task lets go and the arm holds: 0.12 s is the timeout the pose task ran with
# on the real arm, short enough that the arm holds soon after the module goes
# silent. The posture cost is how strongly the joints keep to where they are:
# without it joints 4 and 6 turn against each other when the wrist is nearly
# straight, and at 1.0 the arm trailed by about 0.6 s. With the default 1e-3 the
# joints reversed 109 times a second against 13 at 0.3 (mock arm, a recorded 100 s
# session, no glide). The
# simulated motors trail the real ones, so there the joint filter is off and
# commands may lead the measured joints by 30 deg (the real arm keeps the defaults,
# 5 Hz and 10 deg). Position first: 4 per m of the fingertips' error against 0.5 per
# rad of the orientation's, so a pose the wrist cannot turn to keeps the fingertips
# and gives up the angle. On a recorded session (mock arm) the fingertips then
# stayed within 2.3 cm of their target where the default costs, 1 and 1, left them
# 26 cm off; on reachable poses the orientation error's median was 0.8 deg against
# 0.7.
_CARTESIAN_IK = {
    "robot_model": _MODEL,
    "target_frame": "fingertips",
    "timeout": 0.12,
    "pink": PinkKinematicsConfig(position_cost=4.0, orientation_cost=0.5, posture_cost=0.3),
    **(
        {"joint_command_filter_cutoff_hz": None, "max_command_tracking_error_deg": 30.0}
        if SIMULATED
        else {}
    ),
}

# Piper follows the handheld gripper (sim with --simulation, mock arm with
# --choice arm=mock, real otherwise). It starts folded: the real arm's driver folds
# it at connect and before it stops, the simulated one starts there, on a bare
# floor (the demo scene's table stands where the arm reaches).
teleop_handheld_piper = autoconnect(
    HandheldTeleopModule.blueprint(
        robot_model=_MODEL,
        target_frame="fingertips",
        tool_to_target=_PIPER_TOOL_TO_TARGET,
        # The wrist, the gripper body and its fingers.
        guard_links=[
            "link5",
            "link6",
            "flange_link",
            "gripper_base",
            "gripper_link1",
            "gripper_link2",
        ],
        roll_joint="arm/joint6",
        gripper_stroke_m=PIPER_GRIPPER_STROKE_M,
        # On top of the joint filter the glide still cut joint direction reversals
        # from 17.5 to 6.7 a second (mock arm, a recorded 70 s session). Off in
        # simulation, where the joint filter is off too.
        glide_hz=0.0 if SIMULATED else 4.0,
        # The touch lands 30 cm in front of the base: nearer, below the folded
        # fingertips (19 cm), the elbow is on its stop (see README.md).
        touch_spot_xy=[0.30, 0.0],
    ),
    PiperPoseCoordinator.blueprint(
        instance_name="ControlCoordinator",
        connections=[piper_declaration()],
        tasks=[
            TaskConfig(
                name=CARTESIAN_IK_TASK_NAME,
                type="cartesian_ik",
                joint_names=PIPER_ARM_JOINTS,
                priority=10,
                params=_CARTESIAN_IK,
            ),
            # Opens and closes arm/gripper from gripper_command (0 closed, 1 open).
            TaskConfig(
                name="arm_gripper", type="gripper", joint_names=["arm/gripper"], priority=20
            ),
        ],
    ),
    piper_arm(simulated=SIMULATED, home=PIPER_FOLDED_JOINTS, sim_floor_only=True),
).remappings(piper_remaps(PiperPoseCoordinator))
