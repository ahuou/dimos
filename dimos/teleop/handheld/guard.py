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

"""Floor and reach guard: keeps the arm's target pose off the table and within reach.

Vocabulary:
    target frame: the arm frame cartesian_ik moves (the Piper's ``fingertips``).
    shape: points on the outside of the arm's last parts, in the target frame.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
import pinocchio
import trimesh

from dimos.manipulation.planning.spec.config import RobotModelConfig

Matrix = NDArray[np.float64]

# The wrist roll turns the links before it about the target frame; their shape is
# taken at this many roll angles across the joint's range.
_ROLL_SAMPLES = 17


def tool_shape(
    robot_model: RobotModelConfig, target_frame: str, links: Sequence[str], roll_joint: str
) -> Matrix:
    """Corners of the hull around ``links``' collision meshes, in ``target_frame``.

    The gripper is taken fully open (every joint the arm does not control at its
    upper limit). Links before ``roll_joint`` are swept through its whole range,
    since the roll turns them relative to the target frame.

    Returns:
        Homogeneous points, shape (N, 4).
    """
    xml = robot_model.model.load().xml
    model = pinocchio.buildModelFromXML(xml, mimic=True)
    data = model.createData()
    geometry = pinocchio.buildGeomFromUrdfString(model, xml, pinocchio.COLLISION)
    geometry_data = geometry.createData()
    q = pinocchio.neutral(model)
    for joint_id in range(1, model.njoints):
        if model.names[joint_id] not in robot_model.joint_names:
            index = model.idx_qs[joint_id]
            q[index] = model.upperPositionLimit[index]
    roll = model.idx_qs[model.getJointId(roll_joint)]
    target_id = model.getFrameId(target_frame)
    meshes = {
        index: np.asarray(trimesh.load_mesh(item.meshPath).vertices)
        for index, item in enumerate(geometry.geometryObjects)
        if model.frames[item.parentFrame].name in links
    }
    points = []
    for angle in np.linspace(
        model.lowerPositionLimit[roll], model.upperPositionLimit[roll], _ROLL_SAMPLES
    ):
        q[roll] = angle
        pinocchio.framesForwardKinematics(model, data, q)
        pinocchio.updateGeometryPlacements(model, data, geometry, geometry_data, q)
        target_from_world = data.oMf[target_id].inverse()
        for index, vertices in meshes.items():
            placement = (target_from_world * geometry_data.oMg[index]).homogeneous
            points.append(vertices @ placement[:3, :3].T + placement[:3, 3])
    # The lowest point of any pose of the shape is a corner of its hull.
    corners = trimesh.convex.convex_hull(np.vstack(points)).vertices
    return np.hstack([corners, np.ones((len(corners), 1))])


@dataclass(frozen=True)
class GuardResult:
    target: Matrix
    floor_hit: bool
    reach_hit: bool


@dataclass(frozen=True)
class FloorReachGuard:
    """Moves a target pose (4 x 4, base frame) until every ``shape`` point is above
    ``floor_z`` and ``tool_point`` (the fingertips) within ``reach_m`` of the base.
    Both are homogeneous points in the target frame."""

    shape: Matrix
    tool_point: Matrix
    floor_z: float
    reach_m: float

    def __call__(self, target: Matrix) -> GuardResult:
        out = target.copy()
        # Reach first: pulling the tool point back towards the base's origin can
        # lower it, and the floor must have the last word.
        tool = (out @ self.tool_point)[:3]
        distance = float(np.linalg.norm(tool))
        reach_hit = distance > self.reach_m
        if reach_hit:
            out[:3, 3] += tool * (self.reach_m / distance - 1.0)
        lowest = float((out @ self.shape.T)[2].min())
        floor_hit = lowest < self.floor_z
        if floor_hit:
            out[2, 3] += self.floor_z - lowest
        return GuardResult(out, floor_hit, reach_hit)
