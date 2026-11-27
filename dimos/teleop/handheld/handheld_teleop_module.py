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

"""Teleoperation from a tracked handheld gripper: an arm follows the gripper's pose.

A camera tracker (outside dimos) sends one JSON datagram per camera frame to a UDP
port (see README.md for the format). This module shapes those poses (shaping.py),
keeps the arm's target off the floor and within reach (guard.py), and publishes
what the ``cartesian_ik`` and gripper tasks take: the target pose in the arm's base
frame and the gripper opening. Following starts with a touch: the operator puts the
gripper's tip down on their table, and from then on each pose maps absolutely onto
the arm's table.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import socket
import threading
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from reactivex.disposable import Disposable

from dimos.agents.annotation import skill
from dimos.control.tasks.pose_target_ik import PinkPoseTargetSolver, PoseTargetIKTaskConfig
from dimos.core.core import rpc
from dimos.core.module import Module, ModuleConfig
from dimos.core.stream import In, Out
from dimos.manipulation.planning.spec.config import RobotModelConfig
from dimos.msgs.geometry_msgs.Pose import Pose
from dimos.msgs.geometry_msgs.PoseStamped import PoseStamped
from dimos.msgs.sensor_msgs.JointState import JointState
from dimos.msgs.std_msgs.Float32 import Float32
from dimos.teleop.handheld.guard import FloorReachGuard, tool_shape
from dimos.teleop.handheld.routine import Routine, load_recording, make_routine
from dimos.teleop.handheld.shaping import Follower, Sender, Touch, table_mapping
from dimos.utils.logging_config import setup_logger
from dimos.utils.transform_utils import matrix_to_pose, pose_to_matrix

logger = setup_logger()

Matrix = NDArray[np.float64]

# The send loop runs at least this often (poses, unless silent: see shaping.Sender);
# 20 ms also steps the glide finely enough.
PUBLISH_PERIOD_S = 0.02


class HandheldTeleopConfig(ModuleConfig):
    # UDP port the tracker sends its datagrams to, on global_config.listen_host.
    port: int = 47800
    # The arm's model and the frame cartesian_ik moves; must match the task's.
    robot_model: RobotModelConfig
    target_frame: str
    # Where the target frame sits on the handheld gripper, from the tracker's tool
    # point (the fingertips), in the tool point's axes: [x, y, z, qx, qy, qz, qw].
    tool_to_target: list[float]
    # The arm's last links, kept above the floor, and the wrist roll joint that
    # turns the ones before it (see guard.tool_shape).
    guard_links: list[str]
    roll_joint: str
    # How far the arm's gripper opens, m: a jaw opening this wide or wider is 1.
    gripper_stroke_m: float
    # More points kept above the floor, [x, y, z] in the target frame, for parts the
    # model lacks (a camera on the gripper, say).
    extra_guard_points: list[list[float]] = Field(default_factory=list)
    # Lowest height for any point of guard_links, m above the base's plane, and
    # the farthest the fingertips may go from the base, m. On the real Piper
    # -0.012 lets the fingertips just touch the table the arm stands on; lower, the
    # gripper pressed into the table and the wrist motor cut out. Beyond 0.50 the
    # real arm shook at full extension.
    floor_z: float = -0.012
    reach_m: float = 0.50
    # Glide after the gripper at this frequency (shaping.Glide); 0 for off.
    glide_hz: float = 0.0
    # The touch puts the arm's fingertips on its table at touch_spot_xy (base
    # frame, m), table_z m above the base's plane.
    touch_spot_xy: list[float]
    table_z: float = 0.0


def make_guard(config: HandheldTeleopConfig) -> FloorReachGuard:
    """The floor and reach guard for ``config``'s arm; loads its meshes (seconds)."""
    tool_point = np.linalg.inv(pose_to_matrix(Pose(*config.tool_to_target)))[:, 3]
    shape = tool_shape(
        config.robot_model, config.target_frame, config.guard_links, config.roll_joint
    )
    extra = np.array(config.extra_guard_points, dtype=np.float64).reshape(-1, 3)
    return FloorReachGuard(
        shape=np.vstack([shape, np.hstack([extra, np.ones((len(extra), 1))])]),
        tool_point=tool_point,
        floor_z=config.floor_z,
        reach_m=config.reach_m,
    )


def parse_message(datagram: bytes) -> dict[str, Any]:
    """The tracker message in ``datagram`` (README.md), its values checked and typed.

    Raises:
        ValueError: it is not one (not JSON, a key missing, a wrong value).
    """
    try:
        msg = json.loads(datagram)
        pose = None if msg["pose"] is None else [float(v) for v in msg["pose"]]
        gap = None if msg["gap"] is None else float(msg["gap"])
        held, still = bool(msg["held"]), bool(msg["still"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"not a tracker message: {error!r}") from error
    if (pose is not None and len(pose) != 7) or not np.isfinite([*(pose or []), gap or 0.0]).all():
        raise ValueError("not a tracker message: pose must be 7 finite numbers, gap finite")
    return {"pose": pose, "gap": gap, "held": held, "still": still}


class HandheldTeleopModule(Module):
    """Publishes a tracked handheld gripper's pose and jaw opening for ``cartesian_ik``
    and the gripper task.

    Outputs:
        - cartesian_command: the arm's target frame in its base frame, shaped and guarded.
        - gripper_command: jaw opening, 0 closed to 1 open.
    """

    config: HandheldTeleopConfig

    coordinator_joint_state: In[JointState]
    cartesian_command: Out[PoseStamped]
    gripper_command: Out[Float32]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._socket: socket.socket | None = None
        self._tool_to_target = pose_to_matrix(Pose(*self.config.tool_to_target))
        self._guard: FloorReachGuard | None = None
        self._kinematics: PinkPoseTargetSolver | None = None
        # Guards everything below: the receive thread, the joint-state callback and
        # RPC threads all use it.
        self._lock = threading.Lock()
        self._joints: JointState | None = None
        self._following = False
        self._touch = Touch()
        self._mapping = np.eye(4)  # room frame to base frame, fixed by the touch
        self._sender: Sender | None = None
        self._routine: Routine | None = None  # set while replaying
        self._routine_start: float | None = None  # when it started, after the move to it
        self._received = 0
        self._bad = 0  # datagrams skipped, not tracker messages
        self._sent = 0

    @rpc
    def start(self) -> None:
        super().start()
        model = self.config.robot_model
        # The arm's target frame from its joints, as cartesian_ik computes it.
        self._kinematics = PinkPoseTargetSolver(
            PoseTargetIKTaskConfig(
                joint_names=model.joint_names,
                robot_model=model,
                target_frames=(self.config.target_frame,),
            )
        )
        self._guard = make_guard(self.config)
        self.register_disposable(
            Disposable(self.coordinator_joint_state.subscribe(self._on_joint_state))
        )
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind((self.config.g.listen_host, self.config.port))
        self._socket.settimeout(PUBLISH_PERIOD_S)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._thread.start()

    @rpc
    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        super().stop()

    @skill
    def start_handheld_following(self) -> str:
        """Make the arm follow the handheld gripper.

        It waits for the touch: the gripper's tip on the operator's table, jaws
        closed, for half a second. The arm then moves to the same spot on its own
        table and follows.
        """
        with self._lock:
            if self._following:
                return "Already following."
            if self._joints is None:
                return "Not following: no joint state from the arm yet."
            self._following, self._touch = True, Touch()
            self._routine, self._sender = None, None
        return (
            "Waiting for the touch: put the gripper's tip on your table, held like a pen "
            "(fingers 40 deg or more below level), close the jaws and hold half a second."
        )

    @skill
    def stop_handheld_following(self) -> str:
        """Stop following the handheld gripper, or replaying; the arm holds where it is."""
        with self._lock:
            self._following, self._routine = False, None
        return "Stopped; the arm holds where it is."

    @skill
    def replay_routine(self, recording: str, last_s: float = 0.0, speed: float = 1.0) -> str:
        """Replay a routine recorded while following: the arm's fingertips and jaw do
        again what they did, at the same places. Time in which nothing moved is
        skipped. The arm first moves from where it is to the routine's first pose (at
        15 cm/s and 45 deg/s). Stops following; stop_handheld_following stops it.

        Args:
            recording: the memory.db of a ``dimos run --record sqlite`` while following.
            last_s: replay only the last this-many seconds of movement; 0 for all.
            speed: 1 at the recorded pace, 0.5 half as fast.
        """
        poses, jaws = load_recording(recording)
        if not poses or not jaws:
            return "Not replaying: the recording has no targets or no jaw openings."
        routine = make_routine(poses, jaws, last_s, speed)
        now = time.monotonic()
        with self._lock:
            if self._joints is None:
                return "Not replaying: no joint state from the arm yet."
            assert self._guard is not None
            arm = self._arm_pose(self._joints)
            follower = Follower(arm, self._guard, self.config.glide_hz, now)
            self._following, self._sender = False, Sender(follower, now)
            self._routine, self._routine_start = routine, None
        return f"Moving to the routine's first pose, then replaying {routine.duration:.1f} s."

    @rpc
    def get_status(self) -> dict[str, Any]:
        """Following on or off, waiting for the touch or engaged, paused or not, and
        the counters."""
        with self._lock:
            status: dict[str, Any] = {
                "following": self._following,
                "waiting_for_touch": self._following and self._sender is None,
                "engaged": self._sender is not None,
                "replaying": self._routine is not None,
                "received": self._received,
                "bad": self._bad,
                "sent": self._sent,
            }
            if self._sender is not None:
                status["paused"] = self._sender.follower.paused
                status["silent"] = self._sender.silent
                status.update(asdict(self._sender.follower.counts))
            return status

    def _on_joint_state(self, msg: JointState) -> None:
        with self._lock:
            self._joints = msg

    def _receive_loop(self) -> None:
        """Take the tracker's datagrams and publish, at least every PUBLISH_PERIOD_S."""
        assert self._socket is not None
        while not self._stop_event.is_set():
            bad = False
            try:
                msg = parse_message(self._socket.recv(65536))
            except TimeoutError:
                msg = None
            except ValueError:  # skipped and counted; the next one may be good
                msg, bad = None, True
            now = time.monotonic()
            with self._lock:
                self._bad += bad
                opening = self._on_message(msg, now) if msg is not None else None
                if self._routine is not None:
                    opening = self._play(now)
                elif not self._following:
                    self._sender = None
                pose = self._pose_to_send(now) if self._sender is not None else None
            # Without poses, cartesian_ik lets go after its timeout and the arm holds.
            if pose is not None:
                self.cartesian_command.publish(PoseStamped(matrix_to_pose(pose)))
            if opening is not None:
                self.gripper_command.publish(Float32(opening))

    def _on_message(self, msg: dict[str, Any], now: float) -> float | None:
        """Take one tracker message; returns the gripper opening to send, if any.

        Caller holds the lock.
        """
        self._received += 1
        if not self._following:
            return None
        # A missing pose, or one the tracker repeated from an older frame, is not news.
        usable = msg["pose"] is not None and not msg["held"]
        tool = pose_to_matrix(Pose(*msg["pose"])) if usable else None
        if self._sender is None:
            touch = self._touch.on_message(tool, msg["gap"], now)
            if touch is None:
                return None
            assert self._guard is not None and self._joints is not None
            spot = np.array([*self.config.touch_spot_xy, self.config.table_z])
            self._mapping = table_mapping(touch, spot)
            arm = self._arm_pose(self._joints)
            self._sender = Sender(Follower(arm, self._guard, self.config.glide_hz, now), now)
        pose = self._mapping @ tool @ self._tool_to_target if tool is not None else None
        self._sender.follower.on_pose(pose, bool(msg["still"]), now)
        # The jaw opening of a held frame is as old as its pose.
        if pose is None or msg["gap"] is None:
            return None
        return float(np.clip(msg["gap"] / self.config.gripper_stroke_m, 0.0, 1.0))

    def _play(self, now: float) -> float:
        """Give the follower the routine's pose due now; returns the jaw opening due.

        Its first pose until the follower has caught up with it, then the routine
        from there; done once the last pose has gone out (the sender falls silent).
        Caller holds the lock.
        """
        assert self._routine is not None and self._sender is not None
        follower = self._sender.follower
        if self._routine_start is None and not follower.catching_up:
            self._routine_start = now
        t = 0.0 if self._routine_start is None else now - self._routine_start
        pose, opening = self._routine.at(t)
        follower.on_pose(pose, False, now)
        if t > self._routine.duration and self._sender.silent:
            self._routine = None
        return opening

    def _arm_pose(self, joints: JointState) -> Matrix:
        """The arm's target frame, from its measured joints."""
        assert self._kinematics is not None
        frame = self.config.target_frame
        return pose_to_matrix(self._kinematics.frame_poses(joints, [frame])[frame])

    def _pose_to_send(self, now: float) -> Matrix | None:
        """Caller holds the lock."""
        assert self._sender is not None
        pose = self._sender.pose_to_send(now)
        self._sent += pose is not None
        return pose
