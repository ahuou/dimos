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

from dimos.msgs.geometry_msgs.Pose import Pose
from dimos.teleop.handheld.playback import handheld_session
from dimos.teleop.handheld.shaping import Touch
from dimos.utils.transform_utils import pose_to_matrix


def test_playback_starts_with_the_touch() -> None:
    detector = Touch()
    touches = [
        detector.on_message(pose_to_matrix(Pose(*m["pose"])), m["gap"], m["t"])
        for m in handheld_session()
        if m["t"] < 1.0
    ]

    assert any(touch is not None for touch in touches)
