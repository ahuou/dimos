# Handheld teleop

An arm follows a handheld gripper one to one. A camera tracker (not part of dimos)
tracks the gripper and sends its pose and jaw opening over UDP;
`HandheldTeleopModule` turns these into what dimos's `cartesian_ik` task takes:
absolute target poses in the arm's base frame (and jaw openings for the gripper
task).

Following starts with a touch, and from it the mapping is absolute, table to table:

1. The arm stands at its folded home.
2. The operator puts the gripper's tip down on their table, held like a pen (fingers
   40 degrees or more below level), and closes the jaws for half a second. The
   gripper cannot feel the table: the closed jaws are the signal (jaws under 12 mm;
   the gyro is not used).
3. The touched point maps to a spot on the arm's table (`touch_spot_xy`, `table_z`;
   30 cm in front of the Piper's base, on the base's plane), turned
   about the room's vertical (its z) so the direction the gripper points becomes
   the arm's forward (the base's x). Held straight down, within 15 degrees, the
   gripper's top gives the heading instead of its fingers.
4. The arm moves from home to that pose at 15 cm/s and 45 deg/s, then follows one
   to one: the same height above its table, the same offset from the touch point,
   the same tilt.

Nothing is sent before the touch. The arm touches its table tip-down from 5 cm out
but with its fingers within 20 degrees of level only from about 44 cm out, which is
why the touch must be tip-down: a touch with the fingers less than 40 degrees below
level is not taken.

Each pose sent is the arm's target as it is: `cartesian_ik` pairs nothing, so the
target for a given gripper pose depends only on the touch, not on where the arm is
or how often the module went silent. Between the tracker and the task the module:

- holds the target while the gripper lies still, ignores steps smaller than a few
  millimetres, ignores tracker jumps, and pauses after 1 s without usable poses; after
  a pause the gap to the gripper closes at a limited speed on top of the gripper's own
  motion, always with the same mapping;
- optionally glides after the gripper (a critically damped follower);
- keeps the arm's wrist, gripper body and open fingers above a floor and its
  fingertips within a reach, using the shape of the arm's own collision meshes;
- goes silent while the target is unchanged: 0.12 s later `cartesian_ik` lets go
  and the arm holds; resuming is sending targets again.

`cartesian_ik` moves the arm's fingertips and puts position first (its position
cost 4 per m, orientation 0.5 per rad): where the wrist cannot turn to the gripper's
orientation, the fingertips stay with the gripper's and the angle gives way.

The tuned numbers and their reasons are in `shaping.py`.

## Parts the model lacks

The guard's shape comes from the arm model's collision meshes. A part the model does
not have, such as a camera on the gripper, can be added as points in the target
frame (the Piper's `fingertips`, 13.75 cm out from `gripper_base`: z along the
fingers, y across the jaws), for
example the corners of a box around it, in a JSON config file given with `--config`:

```json
{"handheldteleopmodule": {"extra_guard_points": [
  [-0.03, -0.05, -0.1775], [-0.03, -0.05, -0.0375], [-0.03, 0.05, -0.1775], [-0.03, 0.05, -0.0375],
  [-0.085, -0.05, -0.1775], [-0.085, -0.05, -0.0375], [-0.085, 0.05, -0.1775], [-0.085, 0.05, -0.0375]
]}}
```

That box is 3 to 8.5 cm out on the gripper's -x side, 10 cm wide, from 4 cm behind
the mounting face to 10 cm in front of it: a camera mounted on top of the gripper.

## Message format

The tracker is not part of dimos. It sends one JSON object per camera frame (about
30 a second; the shaping's numbers were measured at that rate), each as one UDP
datagram, to `listen_host` (`127.0.0.1` by default, `--listen-host`) on port
`--handheldteleopmodule.port` (47800 by default). The module reads `pose`, `gap`,
`held` and `still`, which must be present; it uses each datagram's arrival time.

```json
{"t": 1234.567, "pose": [0.31, -0.02, 0.18, 0.0, 0.4226, 0.0, 0.9063], "gap": 0.042,
 "held": false, "anchors_seen": 2, "still": false}
```

| Key | Meaning |
|-----|---------|
| `pose` | the gripper's tool point in the room's frame: `[x, y, z]` in m and the quaternion `[qx, qy, qz, qw]`; or `null` when not tracked |
| `gap` | jaw opening, m, or `null` when not seen |
| `held` | `true` when `pose` repeats an older frame's; the module then ignores `pose`, and `gap` too except while waiting for the touch, where a held frame's jaw opening counts |
| `still` | `true` while the gripper lies on something (the tracker's camera gyro is quiet) |
| `t`, `anchors_seen` | the tracker's own time (s) and room markers seen; not used |

- The room's frame has z up; its origin and heading do not matter, the touch fixes them.
- The tool point is the middle between the fingertips, its x along the fingers, z
  out of the gripper's top (y across the jaws). The example's tool point is tipped
  50 degrees down.
- Gaps between datagrams: under 0.5 s during the touch; after 1 s without a usable
  pose the module pauses and catches up when poses come back.
- `dimos/teleop/handheld/playback.py` builds these datagrams (`datagram()`).

## Try it without hardware

`playback.py` plays a generated 16.5 s session to the module as a tracker would,
in real time: the touch (tip down, jaws closed, held for 2.5 s while the arm goes
to its table), a lift, a short path with the jaws opening and closing, and the tip
back down on the table.

```sh skip
dimos --viewer none --simulation run teleop-handheld-piper --daemon
python -m dimos.teleop.handheld.playback
```

The simulated arm unfolds onto its table, then follows the gripper. A run with a
real arm needs a tracker that sends the datagrams above.

## Run it

On dimos's mock arm (every joint target comes straight back), in MuJoCo, or on a
real Piper on CAN port `can0`:

```sh skip
dimos --viewer none run teleop-handheld-piper --choice arm=mock
dimos --viewer none --simulation run teleop-handheld-piper --mujocosimmodule.headless true
dimos --viewer none run teleop-handheld-piper --piperconnection.can-port can0
```

The arm starts folded (`PIPER_FOLDED_JOINTS`): the real arm's driver moves it
there at connect and before it stops (its `home`), the mock arm starts there, and
so does the simulated arm, on a bare floor. In simulation `cartesian_ik`'s joint filter and the glide are off,
because the simulated motors trail the real ones (see `blueprints.py`).

Start and stop following from `dimos shell`, from another script, or as skills from
an agent:

```python skip
from dimos.porcelain.dimos import Dimos

app = Dimos.connect()
handheld = app.get_module("HandheldTeleopModule")
handheld.start_handheld_following()
print(handheld.get_status())
handheld.stop_handheld_following()
```

Then point the tracker at the port and do the touch; `get_status()` says
`waiting_for_touch` until then.

## Record and replay a routine

Recording is dimos's own `--record`: it writes the module's targets
(`cartesian_command`, already in the arm's base frame) and jaw openings
(`gripper_command`) to `recordings/<run-id>/memory.db` for the whole run (the run id
is in `dimos status`). Only targets sent while following are in it.

```sh skip
dimos --viewer none --simulation --record sqlite --record-topics cartesian_command,gripper_command \
  run teleop-handheld-piper --mujocosimmodule.headless true
```

Replaying takes that file, in the same run or any later one:

```python skip
handheld.replay_routine("recordings/<run-id>/memory.db")             # all of it
handheld.replay_routine("recordings/<run-id>/memory.db", last_s=20)  # its last 20 s of movement
handheld.replay_routine("recordings/<run-id>/memory.db", speed=0.5)  # half as fast
handheld.stop_handheld_following()  # stops a replay too; the arm holds
```

- Time in which nothing moved does not count, for `last_s` and in the replay: a
  stretch with no target sent (the module goes silent on an unchanged target) and
  the jaw within 5 % of its stroke is cut down to 0.1 s (`routine.py`).
- The replay stops following. The arm first moves from where it is to the routine's
  first pose, as after a touch (the gap closes at 15 cm/s and 45 deg/s); the routine
  starts once it is there.
- Each recorded target goes through the same follower as live poses: the floor and
  reach guard, the jump filter, the step hold and the glide.

## Limits seen in simulation

- Near the folded pose the Piper's elbow (joint 3) is on its stop at 0, so a target
  the arm could only reach by folding tighter is out of reach. This is why the
  touch spot is 30 cm out rather than straight below the folded fingertips (19 cm).
- In the playback (`playback.py`, MuJoCo, no glide) the fingertips trailed their
  target by 1.7 cm (median over the targets sent) and at most 3.2 cm, and came to
  within 1 cm of the touch spot on the arm's table before the lift.

## Tested

- Unit tests for each shaping piece and the guard: `test_shaping.py`, `test_guard.py`.
- The module's UDP, touch and stop path: `test_handheld_teleop_module.py`.
- From the folded rest, the touch and a move through the shaping into the real
  `cartesian_ik` task on a mock arm: `test_cartesian_ik.py`.
- The playback's datagrams make the touch: `test_playback.py`.
- The real arm's driver starts and stops it folded, the mock arm starts folded:
  `test_blueprints.py`.
- The routine cut and timing, and a replay through the module: `test_routine.py`,
  `test_handheld_teleop_module.py`.
- In MuJoCo: the playback above.

On a real AgileX Piper, following and the replay of a recorded routine were both run,
each after a run in simulation.
