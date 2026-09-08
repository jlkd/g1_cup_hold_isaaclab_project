# G1 reach/hold/lift data-collection protocol

This protocol is for supported, manually taught G1 demonstrations. Collection is
performed in whole-body zero-torque mode with the harness supporting the robot;
deployment remains a separate balanced-stand plus arm-control problem. The
recorder must remain read-only with respect to robot commands.

## Current dataset status

The immutable source is `~/g1_expert_data/reach_hold_lift`. The verified derived
index is `assets/generated/expert_dataset_v2/index.jsonl`.

- 56 episodes, 78,710 samples and 1,573.42 seconds of telemetry.
- 28 nominal successes are eligible for the nominal motion prior.
- 6 low-lift successes are kept as a separate prior, not mixed with nominal data.
- 10 failures: two each at approach, contact, bilateral hold, lift start and
  lowering/put-back.
- 7 cup-pose-unknown, 2 unphased, 2 phase-ambiguous and 1 smoke-test episode are
  excluded from the nominal prior.
- 51 episodes pass telemetry validation and 5 carry warnings.

The existing recordings contain 50 Hz joint/IMU telemetry, but no synchronized
RGB-D cup trajectory, measured per-episode table pose, or controller command.
The reported `0.25-0.31 m` waist-front-to-table-near-edge distance is therefore
only session metadata. It is used for simulation randomization; it must not be
imputed as an exact distance for any recorded episode.

## Canonical phase schema

Mark a boundary once, at the instant described below. Left and right contact may
occur in either order.

| Boundary | Meaning |
|---|---|
| `approach_start` | Either hand starts a directed motion toward the cup. |
| `left_contact` | Left rubber hand first touches the cup. |
| `right_contact` | Right rubber hand first touches the cup. |
| `bilateral_hold` | Both hands have stable opposing contact. |
| `lift_start` | The cup first leaves the table. |
| `physical_lift_apex` | Cup reaches its greatest physical height. |
| `lower_start` | Intentional downward motion begins. |
| `placed` | Cup is supported by the table again and vertical motion has stopped. |
| `release_start` | The hands begin reducing or removing bilateral contact. |
| `release_complete` | Both hands are clear and the cup remains on the table. |

Record `episode_stop` separately with outcome `success`, `failure`, or `abort`.
For failures, also record `failure_stage`, `failure_reason`, and the last completed
boundary. Useful reason codes include `miss`, `single_hand_only`, `cup_slip`,
`insufficient_lift`, `cup_tip`, `table_collision`, `unstable_placement`,
`release_tip`, `operator_abort`, and `sensor_failure`. Never induce an unsafe
collision merely to collect a failure.

The old recorder's `lift_apex` button was pressed while lowering or putting the
cup back. In derived schema v2 it is deliberately relabeled `lower_start`; it is
not evidence of the physical apex. Do not edit the old event files.

## Required per-episode metadata

Measure these values after the robot, table and cup have stopped moving. Store
the values and coordinate-frame name, not only a range or a prose note.

1. Exact waist-front to table near-edge clearance in metres. The planned test
   values are `0.25`, `0.28`, and `0.31 m`.
2. Table top plane in `base_stabilized`: height, normal, near-edge line, and the
   table dimensions used in that episode.
3. Cup six-degree-of-freedom start pose in `base_stabilized`, including the cup
   center `(x, y, z)`, pose timestamp, estimator status, confidence, depth-inlier
   count, and calibration version.
4. Cup pose again at physical apex, placement, release completion, and episode
   stop. Continuous synchronized cup pose is preferred.
5. Cup condition and measured mass: `empty = 0.1547 kg` or
   `filled = 0.4491 kg`. Record actual mass if it is reweighed.
6. Cup geometry/version, table identity, robot mode, harness/support state,
   operator, session ID, and whether the cup/table were mechanically fixed.
7. Intended trial cell: clearance, lateral offset, mass, and planned outcome.

Keep the cup fixed at its marked start location for nominal data. If it moves,
do not guess its location: retain the episode only when start and end pose are
valid, and label the displacement explicitly.

## Streams and time synchronization

At minimum, record the following on one time base:

- `q29`, `dq29`, `tau_est29`, motor mode, temperature, voltage, robot tick and
  source sequence at 50 Hz;
- pelvis IMU quaternion (`w,x,y,z`), gyro and accelerometer;
- RGB frame, metric depth frame, YOLO box/confidence and cup pose with original
  sensor timestamps;
- every phase event and metadata edit using `host_monotonic_ns`;
- if a deployment controller is later demonstrated, its actual `q_des`,
  `dq_des`, `kp`, `kd`, feed-forward torque and control-mode state.

Do not align remote camera data using receive time alone. Preserve the Jetson
device timestamp and estimate/log its offset to the recorder's monotonic clock,
or synchronize the two hosts and record the residual clock error. The exported
sample should report cup-pose age and validity for every 50 Hz robot row.

`tau_est` is an estimated actuator torque from LowState. It is useful as a noisy
diagnostic feature but is neither the commanded torque nor a calibrated hand/cup
contact force. The current raw `ddq` field is zero/unavailable, and the exported
future `target_q29` is derived from a later joint state rather than a command that
was sent to the robot. Calibrated squeeze-force targets require an instrumented
cup, load cell, wrist force/torque sensor, or tactile sensor.

## Collection sequence

1. Secure the robot in the harness, clear the area, verify emergency-stop access,
   enter the approved zero-torque teaching mode, and verify the recorder writes
   no command topic.
2. Fix or mark the table and cup. Measure the exact geometry above and wait for a
   stable RGB-D pose before enabling the Start button.
3. Start with at least two seconds of stationary pre-roll. Confirm 50 Hz
   LowState, valid IMU, valid metric depth and a fresh cup pose.
4. Teach one smooth trajectory and mark all canonical boundaries. Do not reuse
   `physical_lift_apex` for `lower_start`.
5. Stop after at least one second of stationary post-roll. Select outcome and a
   precise failure reason before finalizing.
6. Immediately check sample rate, gaps/drops, mode transitions, quaternion norm,
   phase order, cup-pose validity/age and exact geometry. Repeat the trial instead
   of repairing missing evidence by hand.
7. After the session, validate the raw archive and create a new derived export;
   never train directly from an unverified recording folder.

## Recommended next dataset

First collect `10-15` clean repetitions at the fixed nominal setup
(`0.28 m`, nominal lateral offset, empty cup). Require exact cup pose and the full
phase sequence, especially physical apex, placement and release. This isolates
trajectory quality before adding geometry variation.

Then use this balanced grid:

- clearance: `0.25`, `0.28`, `0.31 m`;
- cup lateral offset: nominal `-0.03`, nominal, nominal `+0.03 m`;
- mass: `0.1547` and `0.4491 kg`;
- target: 5 valid successes per cell, for 90 successes total.

Randomize trial order rather than collecting all examples of one condition in a
block. Interleave controlled, safe failures across stages instead of placing all
failures at the end of the session. Keep failure episodes out of the expert
motion median; use them for outcome/failure-stage learning and evaluation.

Advance the simulation curriculum in the same order: fixed nominal geometry,
small cup jitter, the three measured clearances, then the complete
`0.25-0.31 m` interval. A learned policy should be promoted only after a seeded,
held-out batch evaluation passes the predeclared success gate for every cell.

## Immutability and versioning

- Treat each finalized raw episode as immutable. Do not rename its directory,
  change metadata/events, or replace trajectory files after manifests are made.
- Put corrections in an append-only annotation/index keyed by source relative
  path plus source manifest SHA-256.
- Preserve raw operator labels and add canonical derived labels alongside them.
- Never overwrite a derived export. Increment the schema/output directory
  (`expert_dataset_v3`, and so on) and include source hashes, builder version,
  calibration version, selection rules, exclusions and file hashes.
- Keep train/validation/test splits grouped by recording session and physical
  setup so near-identical consecutive demonstrations cannot leak across splits.

The current v2 export follows these rules and can be checked without writing:

```bash
cd ~/g1_cup_hold_isaaclab_project
python scripts/build_expert_dataset.py --validate_only
```
