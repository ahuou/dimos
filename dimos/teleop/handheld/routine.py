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

"""A routine recorded while following, made ready to replay.

The recording is dimos's own (``dimos run --record sqlite``): the module's
``cartesian_command`` and ``gripper_command`` streams, which are already targets in
the arm's base frame.

Vocabulary:
    event: one recorded message, (time s, value): a pose or a jaw opening.
    movement time: recorded time with the still stretches cut out.
    still: nothing moves; the module sends no pose (it goes silent on an unchanged
        target) and the jaw opening stays within JAW_STEP.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from dimos.memory.cli.dataset import open_dataset
from dimos.msgs.geometry_msgs.PoseStamped import PoseStamped
from dimos.msgs.std_msgs.Float32 import Float32
from dimos.utils.transform_utils import pose_to_matrix

Matrix = NDArray[np.float64]
V = TypeVar("V")

# Two movements further apart than this count as this far apart: the time between
# is still. While its target moves the module sends a pose every 20 ms.
STILL_GAP_S = 0.1
# A jaw opening this far (share of the stroke) from the last one counted is a
# movement. Lying still, the tracked jaw wandered up to 0.02 from one frame to the
# next (99th percentile, in a recorded session); a grasp moves it by 0.3 or more.
JAW_STEP = 0.05


@dataclass(frozen=True)
class Routine:
    """Poses and jaw openings at their times into the replay, s from 0."""

    pose_times: NDArray[np.float64]
    poses: list[Matrix]
    jaw_times: NDArray[np.float64]
    jaws: list[float]

    @property
    def duration(self) -> float:
        return float(max(self.pose_times[-1], self.jaw_times[-1]))

    def at(self, t: float) -> tuple[Matrix, float]:
        """The pose and jaw opening due ``t`` s into the replay."""
        i = max(int(np.searchsorted(self.pose_times, t, "right")) - 1, 0)
        j = max(int(np.searchsorted(self.jaw_times, t, "right")) - 1, 0)
        return self.poses[i], self.jaws[j]


def load_recording(recording: str) -> tuple[list[tuple[float, Matrix]], list[tuple[float, float]]]:
    """The pose and jaw events of a recording (a ``memory.db`` path or run id)."""
    store = open_dataset(recording)
    store.start()
    try:
        commands = store.stream("cartesian_command", PoseStamped).order_by("ts")
        openings = store.stream("gripper_command", Float32).order_by("ts")
        poses = [(o.ts, pose_to_matrix(o.data)) for o in commands]
        jaws = [(o.ts, float(o.data.data)) for o in openings]
    finally:
        store.stop()
    return poses, jaws


def make_routine(
    poses: Sequence[tuple[float, Matrix]],
    jaws: Sequence[tuple[float, float]],
    last_s: float,
    speed: float,
) -> Routine:
    """The routine in ``poses`` and ``jaws`` with the still stretches cut out: its
    last ``last_s`` s of movement (all of it for 0), at ``speed`` times its pace."""
    moving = [t for t, _ in poses]
    counted = jaws[0][1]
    for t, jaw in jaws:
        if abs(jaw - counted) > JAW_STEP:
            moving.append(t)
            counted = jaw
    moving.sort()
    clock = np.concatenate([[0.0], np.cumsum(np.minimum(np.diff(moving), STILL_GAP_S))])
    start = max(float(clock[-1]) - last_s, 0.0) if last_s > 0 else 0.0

    def timed(events: Sequence[tuple[float, V]]) -> tuple[NDArray[np.float64], list[V]]:
        """From the last event at or before ``start`` on, at their replay times."""
        times = np.interp([t for t, _ in events], moving, clock)
        first = max(int(np.searchsorted(times, start, "right")) - 1, 0)
        return np.maximum(times[first:] - start, 0.0) / speed, [v for _, v in events[first:]]

    return Routine(*timed(poses), *timed(jaws))
