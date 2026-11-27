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

"""Plays a generated handheld session to ``HandheldTeleopModule`` as its tracker
would, so the module can be seen working without a tracker.

Start ``dimos --simulation run teleop-handheld-piper``, then run
``python -m dimos.teleop.handheld.playback``. It starts following and sends
``handheld_session()`` in real time: the touch, a lift, a short path with the jaws
opening and closing, and the tip back down on the table.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import socket
import time
from typing import Any, Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from dimos.porcelain.dimos import Dimos
from dimos.spec.utils import Spec
from dimos.teleop.handheld.handheld_teleop_module import HandheldTeleopConfig

RATE_HZ = 30.0  # one message per camera frame, as the tracker sends them
# The session's key poses, in the operator's table frame (x the way the fingers
# point at the touch, z up, origin at the touched point): time (s), tool point
# (m), heading and tip-down angle of the fingers (deg), jaw opening (m). Between
# them it moves smoothly. The touch is 2.5 s, so the arm has time to reach its table.
_KEYS = [
    (0.0, 0.00, 0.00, 0.00, 0, 60, 0.005),  # the touch: tip down, jaws closed
    (2.5, 0.00, 0.00, 0.00, 0, 60, 0.005),
    (4.5, 0.00, 0.00, 0.15, 0, 10, 0.005),  # lift
    (5.5, 0.05, 0.00, 0.15, 0, 0, 0.060),  # jaws open
    (7.5, 0.10, 0.10, 0.12, 25, 0, 0.060),
    (9.5, 0.05, -0.10, 0.18, -20, 15, 0.060),
    (10.5, 0.05, -0.10, 0.18, -20, 15, 0.010),  # jaws close
    (11.5, 0.05, -0.10, 0.18, -20, 15, 0.060),  # and open
    (13.5, 0.00, 0.00, 0.10, 0, 40, 0.060),
    (15.5, 0.00, 0.00, 0.00, 0, 60, 0.005),  # back on the table
    (16.5, 0.00, 0.00, 0.00, 0, 60, 0.005),
]
# Where the operator's table frame sits in the tracker's room: its origin (m) and
# heading (deg). Any will do, the touch fixes them.
_ROOM_ORIGIN, _ROOM_HEADING_DEG = np.array([-0.75, 1.12, -1.57]), 165.0


class _Following(Spec, Protocol):
    def start_handheld_following(self) -> str: ...
    def stop_handheld_following(self) -> str: ...


def datagram(
    t: float,
    pose: Sequence[float] | None,
    gap: float | None,
    *,
    held: bool = False,
    still: bool = False,
) -> dict[str, Any]:
    """One tracker message (README.md, "Message format")."""
    return {
        "t": float(t),
        "pose": None if pose is None else [float(v) for v in pose],
        "gap": None if gap is None else float(gap),
        "held": bool(held),
        "anchors_seen": 2,
        "still": bool(still),
    }


def handheld_session() -> list[dict[str, Any]]:
    """The tracker's messages of a short generated session (``_KEYS``)."""
    keys = np.array(_KEYS, dtype=np.float64)
    messages = []
    for t in np.arange(0.0, keys[-1, 0] + 1e-9, 1.0 / RATE_HZ):
        k = min(int(np.searchsorted(keys[:, 0], t, side="right")) - 1, len(keys) - 2)
        u = np.clip((t - keys[k, 0]) / (keys[k + 1, 0] - keys[k, 0]), 0.0, 1.0)
        x, y, z, heading, tip_down, gap = keys[k, 1:] + (u * u * (3 - 2 * u)) * (
            keys[k + 1, 1:] - keys[k, 1:]
        )
        turn = Rotation.from_euler("z", _ROOM_HEADING_DEG, degrees=True)
        position = _ROOM_ORIGIN + turn.apply([x, y, z])
        rotation = turn * Rotation.from_euler("ZY", [heading, tip_down], degrees=True)
        messages.append(datagram(t, [*position, *rotation.as_quat()], gap))
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port", type=int, default=HandheldTeleopConfig.model_fields["port"].default
    )
    parser.add_argument("--speed", type=float, default=1.0, help="1 in real time")
    args = parser.parse_args()
    messages = handheld_session()
    app = Dimos.connect()
    module = app.find_module_by_spec(_Following)
    module.stop_handheld_following()  # a new touch, also when it was following already
    print(module.start_handheld_following())
    app.stop()
    start = time.monotonic()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for message in messages:
            time.sleep(max(0.0, start + message["t"] / args.speed - time.monotonic()))
            sock.sendto(json.dumps(message).encode(), (args.host, args.port))


if __name__ == "__main__":
    main()
