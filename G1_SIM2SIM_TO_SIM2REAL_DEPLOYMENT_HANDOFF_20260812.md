# G1 cup manipulation: cross-computer Sim2Sim-to-Sim2Real handoff

**Date:** 2026-08-12  
**Robot:** Unitree G1 EDU, 29 DoF, static rubber hands  
**Task:** reach a fixed cup with both hands, establish bilateral contact, lift,
lower toward the original area, and release. The cup does not have to remain
standing after release.

## 1. Read this first

This is the authoritative handoff for moving the current research from this
computer to another computer and eventually to the physical G1.

The project has two related, but separately owned, tracks:

1. **Manipulation:** expert data -> Isaac Lab -> MuJoCo Sim2Sim -> supervised
   Sim2Real using the G1 upper-body DDS overlay.
2. **Perception/navigation:** D435i + MID-360 -> cup coordinates, FAST-LIO2,
   RTAB-Map, local obstacle fusion, and a navigation dashboard.

The physical cup task should initially use navigation only to reach a staging
pose. Navigation must then stop commanding motion before the manipulation
controller obtains arm ownership.

The agreed long-term navigation design is FAST-LIO2 pose + RTAB-Map persistent
map + rolling MID-360/D435 height-aware local geometry + Nav2 global planning,
with MPPI planned as the future continuous local controller and a deterministic
collision veto last. BEVFusion is used as the **concept** of projecting sensor
geometry into a common bird's-eye representation; Cubify Anything/CuTR is a
later object-cuboid proposal layer; DualMap is a later semantic/global-local
map layer. None of those learned components may erase raw occupied geometry or
serve as the only collision authority.

> **Current deployment status: NOT APPROVED.** The selected plan and Recovery
> PPO are simulation artifacts. There is no production real-robot policy
> adapter in this project. Do not load `model.zip` and send its output to the
> G1. The next implementation stage is a read-only/shadow adapter; it must stop
> for review before gaining a DDS publisher.

### What is usable today

| Component | Current evidence | Allowed use |
|---|---|---|
| Portable MuJoCo handoff | Manifest and package hashes verified | Offline Sim2Sim reproduction |
| Contact-optimized 14-joint plan | 120/144 in the selected narrow comparison | Simulation and shadow calculations only |
| Recovery PPO | 143/144 narrow; 93/96 at wider `+/-5 mm` where nominal was 96/96 | Simulation only |
| Known-mass selector | 144/144 in simulation | Simulation only; requires externally known payload |
| Passive G1 expert recorder | Read-only `rt/lowstate` | State validation and supported teaching |
| `g1_left_arm_lift_test.py` | Ownership smoke and one `+5 deg` left-arm probe completed | Repeat the same bounded probe with full operator safeguards |
| Full cup trajectory adapter | Does not exist | Must be implemented and qualified |
| Ordinary D435i `G1D1` sender | Successfully used without taking factory RGB | Passive perception |
| Paired D435i color/depth `G1D2` | Implemented, not live-qualified | Offline/controlled qualification only |
| Obstacle-navigation dashboard | Mapping/planning/perception research; current status remains plan-only | Do not give it simultaneous motion authority during manipulation |

## 2. The decisive Sim2Real blocker

The Recovery PPO takes **62 observations** and produces **14 bounded arm
residuals**. Its observation is:

| Group | Values |
|---|---:|
| Phase sine/cosine | 2 |
| Normalized arm tracking error | 14 |
| Normalized arm velocity | 14 |
| Exact cup displacement XYZ | 3 |
| Exact cup quaternion WXYZ | 4 |
| Exact cup linear velocity XYZ | 3 |
| Exact cup angular velocity XYZ | 3 |
| Left/right hand contact force | 2 |
| Bilateral-contact flag, lifted flag, normalized cup mass | 3 |
| Previous residual action | 14 |
| **Total** | **62** |

The physical G1 in this project has static/fake rubber hands and no calibrated
hand pressure or force sensor. `LowState.motor_state[].tau_est` is an estimated
actuator torque; it is **not** a measured hand-cup contact force. The current
RGB-D viewer also does not provide exact simulator-style cup pose and twist.

Therefore, the Recovery PPO cannot be deployed by filling unavailable inputs
with zero or by substituting `tau_est`. One of these must happen first:

1. add and calibrate tactile, load-cell, instrumented-cup, or wrist force/torque
   sensing; or
2. train and independently validate a deployable-observation student policy
   that does not require privileged contact force or exact simulator state.

The first physical target is consequently the **smoothed nominal 14-joint
trajectory with the learned residual disabled**, first in shadow mode and then
through bounded qualification stages. Recovery comes later.

## 3. Immutable research artifacts

### 3.1 Source-computer locations and hashes

| Artifact | Source path | SHA-256 |
|---|---|---|
| Portable MuJoCo archive | `/home/jykd/Desktop/鏉?g1_cup_hold_mujoco_handoff_20260729.tar.gz` | `a880a544055c1a245695587b81bd2f244c21dfbc2238cce2f09cde47251d2b25` |
| Selected nominal plan | `/home/jykd/g1_cup_hold_isaaclab_project/assets/generated/dmp_ik_retrieval_cem_material_robust.npz` | `43b9f3d759f13b3210856af23d5a2e5054c48f2cd57a9d3388b7dd7b25f0434a` |
| Selected Recovery PPO | `/home/jykd/g1_cup_hold_isaaclab_project/logs/mujoco_recovery_retrieval_material_v3_safe/model.zip` | `8550283b0673f76b89ed2a057f6f2ee90268e04d7108ad4ba912b946785e0add` |
| Authoritative comparison | `/home/jykd/g1_cup_hold_isaaclab_project/outputs/sim2sim/recovery_retrieval_material_v3_safe_final_comparison.json` | `c64fb0a330795f03af2b94ecb68c152eddeb2a3c33219428a5e5a4a41a1f7136` |
| MuJoCo collidable URDF | `/home/jykd/g1_cup_hold_isaaclab_project/assets/generated/g1_29dof_collidable.urdf` | `7eb207a2735b625518c1db2bba151fc599aa569acdd5b004a89ca63b7d14209a` |
| Robust-v2 cup ONNX model | `/home/jykd/unitree_g1_vibes/models/foyes_cup_robust_v2/foyes_cup_robust_v2.onnx` | `881d7aa3a54faa10e5424400732360cfa8c20104a75fdac40d450ab740780fa6` |
| D435i Jetson sender source | `/home/jykd/unitree_g1_vibes/jetson_realsense_suite.py` | `25ffb96b168e4721fe18883a9eb045b05f3bdb305b28c1f58d31a3f7c984c0c3` |
| Guarded arm probe source | `/home/jykd/unitree_g1_vibes/g1_left_arm_lift_test.py` | `d0807112aa5fe16f5c2d6eb0e17002ef0004a0ea7c99c11abc86d1d3c1c1ab59` |

The portable archive also contains `MANIFEST.sha256`. Verify both the outer
archive and every extracted file. Do not overwrite the packaged evidence.

### 3.2 Pinned repositories

| Repository | Upstream | Audited commit |
|---|---|---|
| Unitree SDK2 Python | <https://github.com/unitreerobotics/unitree_sdk2_python> | `7162821df198ba998dbb489effa9b8aa6df6749d` |
| Unitree SDK2 C++ | <https://github.com/unitreerobotics/unitree_sdk2> | `21d0a3b2c46ee48c8fdf2783becb6be3beb0a59b` |
| `unitree_g1_vibes` base | <https://github.com/Sentdex/unitree_g1_vibes> | local base `d10039183c77916feff1d3adb047aed681881db9` |

The hardware safety tools are local additions and are not all contained in the
`unitree_g1_vibes` Git commit. **Cloning only that repository is insufficient.**
Before moving to another computer, make a versioned transfer archive containing
the explicit files in section 15 and generate a SHA-256 manifest. Do not copy
`.venv`, `build`, `install`, caches, logs, or old telemetry as runtime code.

### 3.3 CAD/URDF provenance limitation

The current simulation URDF is a generated collision model. Its hash is pinned,
but this handoff does not prove it was regenerated from the user's preferred
newer STEP file (`绠€鍖栨ā鍨媀2.0`). Do not claim exact CAD equivalence until a
separate link-dimension, joint-axis, mass/inertia, and collision-geometry audit
is recorded.

## 4. Reproduce Sim2Sim on the destination computer

Use Linux x86_64 and Python 3.12 for the closest portable MuJoCo match. A GPU,
CUDA, Isaac Sim, and Isaac Lab are not required for this package.

### 4.1 Transfer and verify

Copy both archive and sidecar from the source computer:

```bash
mkdir -p ~/g1_transfer
cd ~/g1_transfer

# Copy these two files here by scp/rsync/removable media:
# g1_cup_hold_mujoco_handoff_20260729.tar.gz
# g1_cup_hold_mujoco_handoff_20260729.tar.gz.sha256

sha256sum -c g1_cup_hold_mujoco_handoff_20260729.tar.gz.sha256
tar -xzf g1_cup_hold_mujoco_handoff_20260729.tar.gz
cd g1_cup_hold_mujoco_handoff_20260729
sha256sum -c MANIFEST.sha256
```

Expected outer archive digest:

```text
a880a544055c1a245695587b81bd2f244c21dfbc2238cce2f09cde47251d2b25
```

Stop if a digest differs. Do not 鈥渞epair鈥?a mismatch by generating a new
manifest.

### 4.2 Create an isolated simulation environment

```bash
cd ~/g1_transfer/g1_cup_hold_mujoco_handoff_20260729
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-mujoco-lock.txt
```

Reference versions from the source package are Python `3.12.13`, MuJoCo
`3.8.0`, Gymnasium `1.2.1`, Stable-Baselines3 `2.9.0`, NumPy `2.3.1`, and
PyTorch `2.11.0`. CPU replay does not require the original CUDA PyTorch build.

### 4.3 Verify code and run the exact comparison

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/verify_mujoco_handoff.py

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/verify_mujoco_handoff.py --full-episode

python -m pytest -q \
  tests/test_sim2sim_pipeline.py \
  tests/test_mujoco_recovery.py \
  tests/test_material_friction.py \
  tests/test_contact_path_optimization.py
```

Write reproduced results to a new file:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
env -u PYTHONPATH -u LD_LIBRARY_PATH \
python scripts/compare_mujoco_recovery.py \
  --checkpoint logs/mujoco_recovery_retrieval_material_v3_safe/model.zip \
  --plan assets/generated/dmp_ik_retrieval_cem_material_robust.npz \
  --episodes 24 \
  --seed 27301 \
  --residual-limit-rad 0.03 \
  --max-contact-penetration 0.006 \
  --frictions 0.80 0.87 0.94 \
  --output outputs/reproduced_v3_final_comparison.json
```

The authoritative narrow result is nominal `120/144`, Recovery `143/144`, and
a simulated known-mass selector `144/144`. At `+/-5 mm` planar jitter, nominal
was `96/96` and Recovery `93/96`; the learned residual did not generalize better.
These are simulation statistics, not predicted real-robot success rates.

The canonical `outputs/sim2sim/dmp_ik_plan_audit.json` in the larger source tree
may refer to an older nominal plan. Always pass
`assets/generated/dmp_ik_retrieval_cem_material_robust.npz` explicitly and
write a new versioned audit report.

## 5. Exact task and trajectory contract

### 5.1 Scene

| Quantity | Value |
|---|---:|
| Pelvis world height in simulation | `0.740 m`, fixed |
| Table length x width x thickness | `0.55 x 0.65 x 0.028 m` |
| Table top | `0.745 m` |
| Nominal cup center in `pelvis/base_stabilized` | `(0.430, 0.0275, 0.1175) m` |
| Cup height | `0.225 m` |
| Lower / holding / lid diameters | `0.070 / 0.080 / 0.095 m` |
| Empty cup mass | `0.1547 kg` |
| Filled cup mass | `0.4491 kg` |
| Screened hand-cup friction | `0.80, 0.87, 0.94` |

Water is modeled only as rigid added mass. Slosh, changing center of mass, wet
surfaces, compliance, and real friction have not been validated.

### 5.2 Plan timing

The selected NPZ has 241 knots over `20.021331 s`, or approximately `11.987
Hz`. MuJoCo linearly interpolates the plan while physics runs at 120 Hz and PPO
runs at 20 Hz.

| Phase | Plan time |
|---|---:|
| Approach | `0.000000 s` |
| Contact | `6.267262 s` |
| Bilateral hold | `8.744324 s` |
| Lift start | `10.943588 s` |
| Lower start | `14.868347 s` |
| Place/return waypoint | `18.021331 s` |
| Release transition starts | `19.021331 s` |
| Release completes | `20.021331 s` |

A real adapter must interpolate against a monotonic clock and publish at a
separately verified DDS refresh rate (the hardware probe uses 50 Hz). It must
never emit raw 12 Hz knot jumps.

### 5.3 Plan-to-G1 joint mapping

| Plan index | NPZ name | G1 motor index |
|---:|---|---:|
| 0 | `left_shoulder_pitch_joint` | 15 |
| 1 | `left_shoulder_roll_joint` | 16 |
| 2 | `left_shoulder_yaw_joint` | 17 |
| 3 | `left_elbow_joint` | 18 |
| 4 | `left_wrist_roll_joint` | 19 |
| 5 | `left_wrist_pitch_joint` | 20 |
| 6 | `left_wrist_yaw_joint` | 21 |
| 7 | `right_shoulder_pitch_joint` | 22 |
| 8 | `right_shoulder_roll_joint` | 23 |
| 9 | `right_shoulder_yaw_joint` | 24 |
| 10 | `right_elbow_joint` | 25 |
| 11 | `right_wrist_roll_joint` | 26 |
| 12 | `right_wrist_pitch_joint` | 27 |
| 13 | `right_wrist_yaw_joint` | 28 |

The first plan target is:

```text
[+0.379277, +0.389386, +0.041452, +0.223836,
 -0.078243, +0.745013, -0.091784,
 +0.525225, +0.116790, +0.169398, +0.026213,
 +0.092317, +0.735110, -0.527239] rad
```

It is not a safe takeover pose. Do not snap from the live robot pose to this
vector. The final plan target is also not a neutral factory pose, so cleanup
needs a separately verified return/release path.

### 5.4 Current trajectory audit warnings

| Audit item | Current value | Consequence |
|---|---:|---|
| Maximum adjacent knot step | `0.319514 rad` | Too large for raw hardware knot publication |
| Maximum target velocity | `3.83008 rad/s` | Requires time scaling/rate limiting |
| Maximum knot acceleration | `27.7582 rad/s^2` | Requires smoothing and hardware audit |
| Minimum joint-limit margin | `0.07005 rad`, right elbow | Narrow; model/mapping error matters |
| Hardware torque feasibility | Not evaluated | Must be measured before cup contact |

The MuJoCo gains are shoulder/elbow `kp=400`, `kd=8`, `25 Nm` effort and wrist
`kp=80`, `kd=2.5`, `5 Nm` effort. **Never copy these gains to `rt/arm_sdk`.**
The small hardware probe used `kp=60`, `kd=1.5`, but that only validates that
small probe, not the full cup trajectory.

## 6. Destination hardware inventory

Record this inventory before any state-changing RPC or DDS publisher is
created.

| Item | Current known value | Destination action |
|---|---|---|
| Robot model | G1 EDU 29 DoF | Confirm physical model and joint count |
| G1 chassis serial | **Not recorded** | Read the physical label or an authoritative Unitree identity service; do not infer from IP |
| Static hands | Rubber-covered fixed/fake hands, no finger actuation | Confirm hardware has not changed |
| Motion firmware / `ai_sport` build | Exact build not recorded | Record version/build and service hashes |
| Current regular waist mode | 3-DoF/unlocked configuration observed | Read actual FSM; do not infer mode from mechanics |
| D435i model | Intel RealSense D435I | Enumerate on Jetson |
| D435i serial | `346522073096` | Confirm; do not use historical `253843062057` |
| D435i firmware | `5.15.1.55` observed | Record live sender output |
| D435i USB ID | `8086:0b3a`, SuperSpeed | Verify USB topology |
| MID-360 serial | Not pinned | Record if the device/API exposes it |
| Python SDK commit | `7162821df198ba998dbb489effa9b8aa6df6749d` | Check out exactly |
| C++ SDK commit | `21d0a3b2c46ee48c8fdf2783becb6be3beb0a59b` | Check out if native tools are needed |

Create a versioned `deployment_inventory.json` with at least:

```json
{
  "schema_version": 1,
  "robot_model": "Unitree G1 EDU 29DOF",
  "robot_chassis_serial": null,
  "motion_firmware": null,
  "ai_sport_version": null,
  "robot_interface": null,
  "deployment_ipv4": "<ROBOT_LAN_IP>/24",
  "motion_computer_ipv4": "<ROBOT_LAN_IP>",
  "camera_computer_ipv4": "<ROBOT_LAN_IP>",
  "mid360_ipv4": "<ROBOT_LAN_IP>",
  "d435i_serial": "346522073096",
  "d435i_firmware": "5.15.1.55",
  "mid360_serial": null,
  "unitree_sdk2_python_commit": "7162821df198ba998dbb489effa9b8aa6df6749d",
  "plan_sha256": "43b9f3d759f13b3210856af23d5a2e5054c48f2cd57a9d3388b7dd7b25f0434a",
  "checkpoint_sha256": "8550283b0673f76b89ed2a057f6f2ee90268e04d7108ad4ba912b946785e0add",
  "deployment_approved": false
}
```

Leave unknown fields `null`; do not invent values to make the inventory pass.

## 7. Network topology on the new computer

The previously verified direct robot network was:

```text
deployment PC     <ROBOT_LAN_IP>/24
G1 motion PC      <ROBOT_LAN_IP>
G1 Jetson / PC2   <ROBOT_LAN_IP>
MID-360           <ROBOT_LAN_IP>
```

`eno2` was the correct interface only on the original laptop. The destination
computer may use another name. Discover it:

```bash
ip -br link
ip -br address
```

Before assigning `.222`, disconnect or renumber the original `.222` laptop.
Two hosts using `<ROBOT_LAN_IP>` can corrupt DDS, sensor streams, and command
ownership.

Configure the selected wired interface as `<ROBOT_LAN_IP>/24` using the
destination system's NetworkManager/static-network procedure. Then verify with
the actual interface substituted for `eno2`:

```bash
ip -br address show eno2
ping -c 3 -I eno2 <ROBOT_LAN_IP>
ping -c 3 -I eno2 <ROBOT_LAN_IP>
ping -c 3 -I eno2 <ROBOT_LAN_IP>
```

Do not proceed if packets route through Wi-Fi or another interface. Record
`ip route get` results and verify multicast support. Do not hardcode SSH
passwords in scripts or this handoff; use an interactive prompt or configured
site-local keys.

Compare UTC and monotonic timing on the deployment PC and Jetson before
synchronized perception collection. Do not casually alter the G1 clocks;
record the observed offset and use an approved synchronization procedure.

## 8. Install and validate Unitree SDK2 on the destination computer

Use a separate hardware-control environment from the Python 3.12 MuJoCo
environment. The audited laptop used Ubuntu `22.04.5`, Python `3.10.12`,
`unitree_sdk2py 1.0.1`, CycloneDDS `0.10.2`, and NumPy `2.2.6`.

```bash
mkdir -p ~/g1_control
cd ~/g1_control
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python
git checkout 7162821df198ba998dbb489effa9b8aa6df6749d
python -m pip install -e .
```

If CycloneDDS fails to install, follow the pinned SDK README and build the
`releases/0.10.x` CycloneDDS install first; set `CYCLONEDDS_HOME` only to that
scoped installation. Do not substitute an arbitrary newer DDS binding without
requalification.

Verify exactly what Python imports:

```bash
python -c "import importlib.metadata as m, unitree_sdk2py; print(unitree_sdk2py.__file__); print(m.version('unitree_sdk2py')); print(m.version('cyclonedds'))"
git rev-parse HEAD
git status --short
```

Expected SDK commit is `7162821df198ba998dbb489effa9b8aa6df6749d` and
CycloneDDS is `0.10.2`. Do not use the older patched checkout under
`unitree_g1_vibes/unitree_sdk2_python` for hardware arm work.

ROS 2 is not required for the minimal arm-only DDS adapter. The integrated
perception/navigation computer is a separate profile: Ubuntu 22.04, ROS 2
Humble, `ros-humble-rtabmap-ros`, `ros-humble-navigation2`, and
`ros-humble-nav2-bringup`. Rebuild `/home/jykd/g1_nav2_ws` on the destination
machine with `bash scripts/build_workspace.sh` and verify the pinned sources
with `bash scripts/check_revisions.sh`; do not copy its `build/`, `install/`, or
`log/` directories from another host. Exact revisions are in
`/home/jykd/g1_nav2_ws/DEPENDENCIES.lock.yaml`.

## 9. G1 DDS, RPC, and command ownership

### 9.1 Interfaces

| Interface | Role in this project | Rule |
|---|---|---|
| `LocoClient` RPC | Read or deliberately select high-level FSM | Read back every transition; RPC code `0` is not completion |
| `rt/lowstate` | Joint, IMU, motor feedback | Read-only source for adapter and recorder |
| `rt/sportmodestate` | Newer firmware FSM/task state | Read-only when available |
| `rt/arm_sdk` | High-level upper-body overlay with factory balance active | Intended physical manipulation path |
| `rt/user_lowcmd` | Explicit full-body User Development Mode | Suspended qualification only; not standing cup deployment |
| `rt/lowcmd` | Raw low-level motor command | Unqualified and forbidden for this task |

The policy owns only arms 15-28. Legs 0-11 remain under Unitree's factory
balance controller. Waist 12-14 is not a learned action. During the verified
arm-overlay handoff, the safety layer captures the fresh live upper-body pose
and supplies safe waist references while the arm weight is active.

The `rt/arm_sdk` ownership weight is shared by the upper-body command, so the
adapter must not assume that waist 12-14 remains unaffected merely because the
policy has only 14 arm actions. While ownership is positive, waist targets are
explicit safety-layer outputs (initially captured/held or otherwise handled by
a separately validated strategy), never PPO outputs. Qualify waist behavior in
an ownership-only test before any bilateral trajectory.

On `rt/arm_sdk`, `motor_cmd[29].q` is the ownership weight in `[0,1]`; it is not
a joint. `LowState` may expose 35 firmware motor slots, but only 0-28 are named
physical G1 joints here.

Only one process may publish `rt/arm_sdk`. The factory `g1_arm_example` service,
official action console, `run_geoff_gui.py`, an old RL controller, and the new
adapter must never compete. Any program that stops the factory arm service must
restore it in verified cleanup.

### 9.2 Authoritative 29-joint index

| Index | Joint | Index | Joint |
|---:|---|---:|---|
| 0 | left hip pitch | 15 | left shoulder pitch |
| 1 | left hip roll | 16 | left shoulder roll |
| 2 | left hip yaw | 17 | left shoulder yaw |
| 3 | left knee | 18 | left elbow |
| 4 | left ankle pitch/B | 19 | left wrist roll |
| 5 | left ankle roll/A | 20 | left wrist pitch |
| 6 | right hip pitch | 21 | left wrist yaw |
| 7 | right hip roll | 22 | right shoulder pitch |
| 8 | right hip yaw | 23 | right shoulder roll |
| 9 | right knee | 24 | right shoulder yaw |
| 10 | right ankle pitch/B | 25 | right elbow |
| 11 | right ankle roll/A | 26 | right wrist roll |
| 12 | waist yaw | 27 | right wrist pitch |
| 13 | waist roll/A | 28 | right wrist yaw |
| 14 | waist pitch/B |  |  |

Verify signs and offsets through live feedback and bounded single-joint tests.
Matching a joint name is not enough if URDF and firmware signs differ.

## 10. FSM modes and safe selection

| FSM | Meaning on this G1 |
|---:|---|
| 0 | Zero Torque; no balance, unsupported robot can collapse |
| 1 | Damping; no balance |
| 4 | Ready/locked stand |
| 500 | Regular motion, locked/1-DoF waist variant |
| 501 | Regular motion, unlocked 3-DoF waist variant |
| 801 | Older walk/run controller |
| 802 | Updated walk/run controller observed on newer `ai_sport` |

`fsm_id`, `fsm_mode`, and `LowState.mode_machine` are different fields. Read
`GetFsmId()` after every requested transition. A successful RPC return does not
prove the physical transition completed.

Zero Torque is for physically supported manual teaching, not policy deployment.
For standing manipulation, keep the factory balance controller active and use
`rt/arm_sdk`. Physical Debug Mode disables the high-level controller and is not
the correct mode for this overlay.

The first adapter must not autonomously change FSM. The operator should select
and verify a supported stable mode first, and the adapter should assert that it
remains unchanged. Because simulation fixes the waist while FSM 501 permits a
3-DoF waist, monitor waist deviation and body attitude or use a separately
validated stable-waist configuration.

Read-only FSM example:

```python
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

ChannelFactoryInitialize(0, "eno2")  # replace with the destination NIC
loco = LocoClient()
loco.SetTimeout(3.0)
loco.Init()
print(loco.GetFsmId())
```

If a feet-loaded transition to the verified 3-DoF regular controller is
specifically required, use the guarded local tool only after reviewing
`G1_MODE_SWITCHING_GUIDE.md`:

```bash
python3 g1_enter_motion_501.py \
  --interface eno2 \
  --resume-ready \
  --execute \
  --feet-loaded \
  --harness \
  --confirmation 'ENTER G1 FSM 501 WITH FEET LOADED'
```

That command is not a required step when the robot is already in another
qualified compatible factory mode. Do not use `LocoClient.Start()` here; the
audited checkout hardcodes FSM 500 in that call.

## 11. Read-only and bounded hardware qualification

### 11.1 First connected test: no commands

After installing the versioned local transfer bundle:

```bash
cd ~/unitree_g1_vibes
source ~/g1_control/.venv/bin/activate

python3 g1_expert_recorder.py --validate-only --iface eno2

python3 g1_expert_recorder.py \
  --iface eno2 \
  --headless-seconds 5 \
  --collection-regime normal_mode_static_test \
  --mechanical-support none \
  --cup-state none
```

This subscribes only to `rt/lowstate`. Confirm 29-joint mapping, fresh sample
rate, IMU, finite `q/dq/tau_est`, unchanged FSM, and zero DDS topics written.

### 11.2 Existing guarded arm precedent

First run the probe in dry mode; this initializes no DDS:

```bash
python3 g1_left_arm_lift_test.py \
  --interface eno2 \
  --sdk-root ~/g1_control/unitree_sdk2_python \
  --shoulder-pitch-deg 0 \
  --shoulder-roll-deg 5 \
  --elbow-deg 0
```

After full physical safeguards, repeat an ownership-at-current-pose smoke with
no intentional displacement:

```bash
python3 g1_left_arm_lift_test.py \
  --interface eno2 \
  --sdk-root ~/g1_control/unitree_sdk2_python \
  --shoulder-pitch-deg 0 \
  --shoulder-roll-deg 0 \
  --elbow-deg 0 \
  --ownership-smoke-test \
  --manage-factory-arm-service \
  --execute
```

Only then repeat the already validated `+5 deg` left shoulder-roll probe. The
script asks for the exact phrase `MOVE LEFT ARM WITH ARM SDK` interactively.
The clear arm sweep, rated fall-protection harness, remote/e-stop, verified FSM,
fresh feedback, and sole-publisher condition are required.

The probe's current safeguards include 50 Hz publication, `0.12 rad/s` maximum
command speed, `0.12 s` maximum feedback age, `9 deg` maximum tracking error,
`12 Nm` selected-joint `tau_est`, and `6 Nm` torque-rise gates. Those values are
evidence for this bounded probe, not automatic approval for a bilateral 20 s
cup trajectory.

Do not use these alternatives for standing cup deployment:

- `/home/jykd/Desktop/鍙戝竷涓庝氦鎺ュ寘/g1_arm_angle_control_20260727/` is
  deliberately hard-blocked with `HARDWARE_EXECUTION_VALIDATED=False`;
- `RL-shenanigans/g1_arm_policy_controller.py` is an obsolete/simple policy
  controller without this handoff's safety contract;
- `run_geoff_gui.py` has motion-producing initialization;
- the suspended `rt/user_lowcmd` leg/elbow test owns all 29 joints and has no
  standing balance controller.

## 12. D435i and cup perception on the destination setup

### 12.1 Network and camera identity

The G1 camera computer is `<ROBOT_LAN_IP>`, user `unitree`. Authenticate
interactively or with a configured key; do not store the site password in the
deployment bundle.

Current device identity is:

```text
Intel RealSense D435I
serial 346522073096
firmware 5.15.1.55
USB ID 8086:0b3a, SuperSpeed
```

The historical value `253843062057` was rejected by the current Jetson and must
not be reused. Enumerate on every robot/Jetson. Never bind logic to
`/dev/videoN` numbering.

The Jetson is Ubuntu 20.04 aarch64 with Python 3.8.10. The isolated Python
target used on it is `~/venvs/realsense-g1/site-packages`, containing
`pyrealsense2==2.55.1.6486`. The offline ARM64 wheel on the source laptop is:

```text
/home/jykd/unitree_g1_vibes/.packages/
pyrealsense2-2.55.1.6486-cp38-cp38-manylinux2014_aarch64.whl
```

If the target directory must be rebuilt without internet or `sudo`, copy that
wheel to the Jetson and use:

```bash
mkdir -p ~/venvs/realsense-g1/site-packages
python3 -m pip install \
  --no-index \
  --no-deps \
  --target ~/venvs/realsense-g1/site-packages \
  ~/pyrealsense2-2.55.1.6486-cp38-cp38-manylinux2014_aarch64.whl
```

### 12.2 Deploy and validate the ordinary sender

From the deployment PC, copy the pinned sender under an explicit name and
compare SHA-256 on both hosts:

```bash
scp jetson_realsense_suite.py \
  unitree@<ROBOT_LAN_IP>:~/jetson_realsense_suite_rgbd_only.py

sha256sum jetson_realsense_suite.py
ssh unitree@<ROBOT_LAN_IP> \
  sha256sum /home/unitree/jetson_realsense_suite_rgbd_only.py
```

On the Jetson:

```bash
PYTHONPATH="$HOME/venvs/realsense-g1/site-packages${PYTHONPATH:+:$PYTHONPATH}" \
python3 ~/jetson_realsense_suite_rgbd_only.py --validate-only

PYTHONPATH="$HOME/venvs/realsense-g1/site-packages${PYTHONPATH:+:$PYTHONPATH}" \
python3 -c "import pyrealsense2 as rs; print([(d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.serial_number)) for d in rs.context().devices])"
```

Then run the ordinary depth/IMU sender:

```bash
PYTHONPATH="$HOME/venvs/realsense-g1/site-packages${PYTHONPATH:+:$PYTHONPATH}" \
python3 ~/jetson_realsense_suite_rgbd_only.py \
  --client-ip <ROBOT_LAN_IP> \
  --serial 346522073096 \
  --rgbd-only
```

Require model/serial/firmware output, `Metric Z16 TCP listening`, increasing
video frame counters, nonzero valid depth, and live accel/gyro. The ordinary
mode does not request D435 color and does not stop Unitree's factory RGB
service.

| Stream | Transport |
|---|---|
| Factory RGB | multicast `230.1.1.1:1720` |
| Colorized depth preview | UDP `5602` |
| Stereo IR preview | UDP `5603`; disabled under `--rgbd-only` |
| IMU JSON | UDP `5605` |
| Metric depth + calibration `G1D1` | TCP `5604` |

Only one TCP-5604 client is allowed. Close the navigation bridge, cup viewer,
and port probes before starting another client. Never probe 5604 with
`nc`/`telnet`, because the sender treats it as the active metric client.

`realsense-viewer` and the Jetson sender are mutually exclusive RealSense
owners. The paired native color/depth `G1D2` mode is documented in
`/home/jykd/g1_nav2_ws/docs/PAIRED_D435I_RGBD_IMPLEMENTATION_20260811.md` but
is not yet live-qualified; do not automate factory camera service changes.

### 12.3 Cup detector and calibration limitation

The passive laptop viewer is:

```bash
cd ~/unitree_g1_vibes
source ~/g1_control/.venv/bin/activate
python3 g1_cup_coordinate_viewer.py \
  --iface eno2 \
  --inference-hz 5 \
  --stable-frames 5 \
  --max-depth-age 0.3
```

The robust-v2 ONNX model is pinned above, but detection confidence is not
coordinate accuracy. Current `base_stabilized` calibration applies only a
user-confirmed Z offset of `+0.0279 m`; X/Y remain gravity-aligned and unfitted.
It is a same-pose check, not grasp-grade extrinsic calibration.

There is also a target-definition mismatch that must be corrected before a
SceneSpec can drive IK: the existing viewer's manually checked X/Y describe the
cup center, while its Z reference describes the **upper lid surface**. The
simulation coordinate `(0.430, 0.0275, 0.1175) m` is a geometric cup center.
Never pass the mixed viewer XYZ directly to the plan builder. Define one rigid
physical target, estimate all three coordinates for that same target, and then
apply the measured cup geometry to convert lid/table coordinates into the cup
center with uncertainty propagation.

Before physical cup contact, calibrate a rigid fiducial over multiple
non-collinear near/far, left/right, and height poses. The current initial target
is maximum Euclidean error `<=30 mm` and RMSE `<=20 mm` on held-out points, with
static per-axis standard deviation `<=10 mm`. Store camera intrinsics,
camera-to-body transform, timestamp/skew limits, target definition, inlier
count, depth validity, and calibration hashes.

The fixed-waist IK is approximately valid around cup X `0.405-0.435 m`. A live
cup at X `0.478 m` should make the system refuse and request repositioning by
about `4.8 cm`; never silently clamp a live scene to the training coordinate.

## 13. Required real arm adapter architecture

No executable full-trajectory command is provided here because it has not been
implemented or qualified. The next chat should implement the following in
three separately reviewable layers.

### 13.1 Layer A: artifact and trajectory core, pure/offline

This layer must:

- load only the expected NPZ schema;
- verify plan SHA-256 and exact 14-joint names/order;
- reject NaN/Inf, non-monotonic time, joint-limit violations, excessive knot
  steps, and unexpected metadata;
- interpolate on a monotonic clock at a configurable output frequency;
- apply explicit time scaling, velocity, acceleration, and per-cycle position
  limits;
- model a guarded live-pose-to-plan-entry blend or regenerate the plan from a
  captured start pose;
- provide phase labels and a separately defined return/release trajectory;
- never import Unitree SDK2.

Tests must cover each joint index/sign, first-target mismatch refusal, clock
jitter, packet loss simulation, stale perception, and all phase transitions.

### 13.2 Layer B: shadow adapter, read-only DDS

This layer may subscribe to `rt/lowstate` and the passive perception result but
must contain no publisher, RPC, service/action client, or mode change. It should
calculate what would have been commanded and log:

- actual and desired 29-joint vectors;
- mapped 14-arm targets and residuals;
- `q`, `dq`, `tau_est`, tracking errors, saturation flags;
- IMU quaternion/gyro/accel and waist motion;
- FSM ID/mode and any transition;
- feedback/perception age, DDS sequence/gaps, loop timing;
- cup/table coordinate, calibration hash, confidence, depth inliers;
- active phase, mass selection, every gate and stop reason.

Shadow mode must be run through the complete physical scene without creating an
arm publisher. It must demonstrate that the real starting pose, scene, limits,
and timing would pass before Layer C is allowed.

### 13.3 Layer C: guarded `rt/arm_sdk` executor

Only after review, add an explicit `--execute` path that:

1. validates the physical interface and clean official SDK path;
2. proves fresh stable `rt/lowstate` before creating a publisher;
3. reads and locks the expected FSM without changing it;
4. proves no competing `rt/arm_sdk` publisher/service;
5. captures joints 12-28 immediately before ownership;
6. sends the first positive-weight packet at the captured live pose;
7. holds/guards waist 12-14 through the non-policy safety layer;
8. controls arms 15-28 only from the smoothed plan;
9. leaves legs 0-11 untouched;
10. uses generated `MotorCmd` mode fields unchanged and Unitree CRC handling;
11. runs a fixed-rate watchdog loop and logs every cycle;
12. returns/releases ownership smoothly and restores the factory arm service.

The Recovery residual must be hard-disabled for initial hardware stages. Its
maximum remains `+/-0.03 rad` in simulation, but that is not hardware approval.

### 13.4 Mandatory runtime gates

The executor must abort or refuse on:

- stale/missing/duplicate LowState;
- unexpected joint ordering, firmware slots, mode fields, or SDK source;
- FSM/fsm_mode/controller ownership change;
- competing arm publisher;
- starting pose too far from plan entry;
- joint target, rate, acceleration, tracking, or `tau_est` gate;
- excessive waist displacement, IMU tilt/rate, balance step, or base motion;
- perception staleness, coordinate jump, low depth validity, or out-of-range
  cup/table pose;
- loop deadline miss, DDS write failure, network loss, low battery, or operator
  stop;
- unrecognized task phase or missing recovery action.

The starting thresholds should inherit or be more conservative than the
bounded probe, then be justified through telemetry. They must not be inferred
from MuJoCo gains.

### 13.5 Phase-aware stop behavior

A generic 鈥渨eight zero on every fault鈥?can drop a cup. Define and test separate
behavior:

- **before contact:** controlled return to captured safe pose, then smooth
  ownership release if feedback remains healthy;
- **contact/hold/lift:** stop trajectory progression and retain a bounded hold
  only while state/control remain healthy; require operator-controlled lower or
  catch/support procedure;
- **lower/release:** complete only the specifically validated bounded phase;
- **hard feedback/controller fault:** send the one documented best-effort
  weight-zero handoff, close the publisher, and use physical emergency recovery.

The remote/e-stop and a second operator/cup catch must be available. Do not use
Zero Torque as a generic standing emergency stop; Damping is the normal physical
fallback, subject to Unitree's current manual and the support configuration.

## 14. Sim2Sim work still required before Sim2Real

鈥淪im2Sim completed once鈥?is not the final hardware gate. Finish these stages on
the destination computer:

1. reproduce all hashes, tests, and the authoritative MuJoCo comparison;
2. rerun the robust plan audit explicitly on the selected NPZ;
3. resample/time-scale the nominal trajectory to the proposed real output loop
   and verify the same interpolator in MuJoCo;
4. add measured command latency, observation latency/dropouts, joint-state
   noise, actuator/rate limits, and scene-coordinate errors;
5. add a moving/dynamic-base or balance-coupled validation; current pelvis is
   fixed and cannot prove standing payload stability;
6. evaluate empty and filled masses separately; model filled-water slosh or
   conservatively bound it;
7. widen cup/table pose distributions beyond `+/-0.5 mm`; Recovery already
   regressed at `+/-5 mm`;
8. train/test the deployable-observation student or add real force sensing;
9. require the learned method to match or beat nominal on paired held-out
   seeds and every intended mass/friction/pose condition;
10. freeze new hashes and a signed/versioned acceptance report before shadow
   deployment.

Do not promote standalone BC or DAgger from existing results: standalone BC was
`0/64` and standalone DAgger `0/12`. Isaac residual comparisons were close to
the DMP reference but did not establish a learned advantage. The separate
ORCA-hand and RevoLab projects are methodology references, not compatible G1
static-hand policies.

## 15. Versioned transfer bundle for the hardware computer

The next chat should create a new archive, for example:

```text
g1_cup_sim2real_stage0_20260812/
鈹溾攢鈹€ MANIFEST.sha256
鈹溾攢鈹€ STATUS.json
鈹溾攢鈹€ docs/
鈹溾攢鈹€ simulation/                 # or the existing portable MuJoCo archive
鈹溾攢鈹€ hardware/
鈹?  鈹溾攢鈹€ g1_left_arm_lift_test.py
鈹?  鈹溾攢鈹€ g1_enter_motion_501.py
鈹?  鈹溾攢鈹€ g1_enter_ready_suspended.py
鈹?  鈹溾攢鈹€ g1_expert_recorder.py
鈹?  鈹溾攢鈹€ expert_recorder_core.py
鈹?  鈹斺攢鈹€ tests/
鈹溾攢鈹€ perception/
鈹?  鈹溾攢鈹€ jetson_realsense_suite.py
鈹?  鈹溾攢鈹€ g1_cup_coordinate_viewer.py
鈹?  鈹溾攢鈹€ cup_coordinate_backend.py
鈹?  鈹溾攢鈹€ static_calibration.py
鈹?  鈹溾攢鈹€ calibration/g1_rgbd_calibration.json
鈹?  鈹斺攢鈹€ models/foyes_cup_robust_v2/
鈹斺攢鈹€ third_party_revisions.json
```

Include these local documents:

- `/home/jykd/g1_cup_hold_isaaclab_project/README.md`
- `/home/jykd/g1_cup_hold_isaaclab_project/SIM2SIM.md`
- `/home/jykd/g1_cup_hold_isaaclab_project/MUJOCO_HANDOFF.md`
- `/home/jykd/g1_cup_hold_isaaclab_project/RECOVERY_COMPARISON.md`
- `/home/jykd/g1_cup_hold_isaaclab_project/HYBRID_METHOD_COMPARISON.md`
- `/home/jykd/g1_cup_hold_isaaclab_project/DATA_COLLECTION_PROTOCOL.md`
- `/home/jykd/unitree_g1_vibes/G1_MODE_SWITCHING_GUIDE.md`
- `/home/jykd/unitree_g1_vibes/LEFT_ARM_LIFT_TEST.md`
- `/home/jykd/unitree_g1_vibes/G1_DIRECT_CONTROL_PROGRESS_20260727.md`
- `/home/jykd/unitree_g1_vibes/EXPERT_RECORDER.md`
- `/home/jykd/unitree_g1_vibes/PASSIVE_CUP_COORDINATES.md`
- `/home/jykd/g1_nav2_ws/docs/CURRENT_FUSED_NAVIGATION_STATUS_20260812.md`
- `/home/jykd/g1_nav2_ws/docs/G1_OBSTACLE_NAVIGATION_COMPLETE_PLAN_20260807.md`

Do not package credentials, SSH known-host files, virtual environments,
`__pycache__`, ROS `build/install/log`, rejected checkpoints unless explicitly
documented, or mutable telemetry as executable truth. Clone the two official
Unitree SDK repositories at their pinned commits on the destination host.

`STATUS.json` must include `deployment_approved=false` and list the highest
completed stage. Each new generated plan, adapter, checkpoint, calibration, or
test report gets a new digest; never replace an old artifact in place.

## 16. Staged physical qualification

Every stage requires a clear area, rated harness/fall protection appropriate
to the test, remote/e-stop access, an operator at the robot, complete telemetry,
and an explicit pass/fail report. Failure returns to the previous stage; it does
not cause automatic threshold relaxation.

| Stage | Robot output | Required result |
|---:|---|---|
| 0 | None | Destination inventory, hashes, SDK commits, tests and Sim2Sim reproduce |
| 1 | None | Read-only LowState/FSM/perception health and joint mapping pass |
| 2 | None | Full-sequence shadow adapter passes timing, start pose, limits, scene and stop logic |
| 3 | `rt/arm_sdk`, zero displacement | Ownership at live pose and smooth release; no waist/base disturbance |
| 4 | One small joint | Repeat already verified `+5 deg` probe with destination telemetry |
| 5 | Small dual-arm free-space segments | No cup/table; reduced amplitude and speed; tracking/IMU/torque gates pass |
| 6 | Nominal full free-space sequence | Smoothed plan only, residual disabled; phase-aware stop demonstrated |
| 7 | Empty rigid cup | Fixed table/cup, catch/support, calibrated perception, repeated successes |
| 8 | Filled cup | Only after payload, balance, slosh and empty-cup gates |
| 9 | Learned residual | Only after deployable observations/force sensing and independent safety review |
| 10 | Navigation + manipulation | Navigation relinquishes motion authority at staging pose before arm task |

Initial stages should not switch FSM from inside the adapter. Do not test a
full sequence merely because the single-joint probe passed.

## 17. Data collection and real feedback

Existing demonstrations are useful motion priors, not complete force-labeled
expert actions. Raw data is under:

```text
/home/jykd/g1_expert_data/reach_hold_lift
```

The derived v2 dataset contains 56 episodes: 28 nominal, 6 low-lift, 10
failures, and documented exclusions. Earlier `lift_apex` markers actually
represented lower-start and were relabeled accordingly.

Future real episodes should synchronize:

- 29-joint `q/dq/tau_est` and IMU;
- actual controller target and arm ownership weight;
- FSM/controller state and DDS timing;
- calibrated RGB-D cup/table pose and confidence;
- externally measured cup mass;
- true contact/force measurement if added;
- phase/event labels, success/failure reason, interventions;
- camera/SDK/model/calibration/controller hashes.

Zero-torque teaching data includes lower-body behavior that differs from
balanced deployment. The manipulation action mask remains arms 15-28; do not
train the deployment policy to replay zero-torque legs or waist.

## 18. Navigation integration boundary

The current sensor/navigation stack uses FAST-LIO2 for local LiDAR-inertial
odometry, RTAB-Map for persistent occupancy/map work, and rolling MID-360/D435
obstacle products. It is separate from the cup arm controller.

Only one MID-360 application may run. Do not launch `live_points.py`,
`live_slam.py`, `lidar_map_viewer.py`, standalone `g1_sensor_dashboard.py`, and
the integrated navigation runner simultaneously.

The current MID-360 host configuration is
`/home/jykd/unitree_g1_vibes/mid360_config.json`. It uses laptop-side command,
push, point, IMU and log ports `56101/56201/56300/56401/56501`, with lidar-side
ports `56100/56200/56300/56400/56500`. Raw cloud was observed around 10 Hz and
IMU around 200 Hz. No MID-360 serial is pinned, so the destination inventory
must not invent one.

For initial cup qualification:

1. position the robot manually or with a separately qualified navigation run;
2. send zero velocity and verify stationary balance;
3. stop/relinquish the navigation command owner;
4. start the one required D435 metric client and acquire the static scene;
5. run the arm shadow/executor under sole arm ownership.

Do not combine navigation and manipulation command publishers until an explicit
supervisor arbitrates state, ownership, stop behavior, and recovery.

For manual staging only, `keyboard_controller.py` was hardware-tested in FSM
501. On a transferred and verified copy, first run:

```bash
python3 keyboard_controller.py --iface eno2 --check-only
```

If the robot is already in a verified motion mode, use `--no-boot` to avoid its
default hanger/boot initialization. W/S are forward/back, Q/E lateral, A/D yaw,
Space sends zero, and Z/Esc stops and exits. Stop the keyboard process and
verify zero velocity before manipulation; it must never share the mission with
the arm executor in initial qualification.

## 19. Required stop/rollback record

Before an executable adapter can be approved, document and test:

- how Ctrl+C and SIGTERM are handled in every phase;
- maximum feedback/network loss time before command stops;
- exactly when a weight-zero packet is safe or required;
- how a held cup is supported/lowered after a soft abort;
- how factory `g1_arm_example` is restored and verified;
- what the remote operator presses for Damping on current firmware;
- how the process proves its publisher is closed;
- how final FSM, waist/arm pose, battery, and service ownership are logged;
- which files preserve the trace and checksums after an interrupted run.

An executable run must never delete or overwrite prior traces. A non-empty
output directory should cause refusal, as in the simulation tooling.

## 20. Exact instruction for the next chat

Copy the following prompt into the next development chat on the destination
computer:

```text
Read G1_SIM2SIM_TO_SIM2REAL_DEPLOYMENT_HANDOFF_20260812.md completely before
acting. Treat every plan/checkpoint as deployment_approved=false.

Goal for this chat: reproduce the portable MuJoCo evidence and implement only
Stage 0-2 of the G1 cup arm deployment: immutable artifact validation, a pure
trajectory/interpolation core, and a read-only rt/lowstate shadow adapter.

First:
1. Record destination hardware/network/firmware/serial inventory without any
   state-changing robot call.
2. Verify the outer archive, internal MANIFEST, plan/checkpoint hashes, pinned
   Unitree SDK commits, and exact 14-to-29 joint mapping.
3. Re-run verify_mujoco_handoff.py, focused tests, selected plan audit, and the
   authoritative common-seed comparison using a new output path.
4. Create a versioned, SHA-256-manifested deployment bundle. Do not copy a venv,
   ROS build/install/log directories, credentials, or assume the base Git clone
   contains the local safety tools.

Then implement:
- a pure loader/interpolator for
  assets/generated/dmp_ik_retrieval_cem_material_robust.npz;
- strict SHA/schema/name/time/joint/rate/limit validation;
- configurable smoothing/time scaling and guarded live-pose entry/return;
- a shadow CLI that reads only rt/lowstate, FSM, and fresh passive scene data;
- complete timing, q/dq/tau_est, IMU, FSM, scene, phase, gate and stop telemetry;
- tests proving the shadow path has no DDS publisher, RPC, service/action client,
  mode switch, rt/arm_sdk, rt/lowcmd, or rt/user_lowcmd path.

Do not add or run --execute in this chat. Do not deploy Recovery PPO: its 62-D
observation requires unavailable exact cup pose/twist and bilateral contact
forces. Do not substitute tau_est or zeros. Keep the learned residual disabled.

Stop and report for review with:
- files changed and their purpose;
- manifests/hashes;
- exact commands/results;
- reproduced Sim2Sim success table;
- selected interpolation/rate-envelope audit;
- shadow telemetry and every rejected gate;
- unresolved requirements before an rt/arm_sdk publisher can be added.
```

## 21. Primary references

Local, project-specific references are the files in section 15. Upstream
references used by this project include:

- Unitree SDK2: <https://github.com/unitreerobotics/unitree_sdk2>
- Unitree SDK2 Python: <https://github.com/unitreerobotics/unitree_sdk2_python>
- Unitree G1 replay/selective-control reference:
  <https://github.com/GetSoloTech/unitree-g1-replay>
- Intel RealSense librealsense:
  <https://github.com/realsenseai/librealsense>
- Livox SDK2: <https://github.com/Livox-SDK/Livox-SDK2>
- FAST-LIO2: <https://github.com/hku-mars/FAST_LIO>
- RTAB-Map: <https://github.com/introlab/rtabmap>
- ROS 2 Nav2: <https://github.com/ros-navigation/navigation2>
- Nav2 MPPI controller:
  <https://github.com/ros-navigation/navigation2/tree/main/nav2_mppi_controller>
- BEVFusion (BEV projection/fusion concept, not its automotive network):
  <https://github.com/mit-han-lab/bevfusion>
- Cubify Anything / CuTR (later 3-D cuboid proposal, not collision authority):
  <https://github.com/apple/ml-cubifyanything>
- DualMap (later semantic/global-local map research):
  <https://github.com/eku127/dualmapofficialpytorch>
- Stable-Baselines3 PPO:
  <https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html>

These references describe APIs and algorithms. They do not override the pinned
local versions, robot-specific joint/FSM audit, or the staged safety gates in
this handoff.

## 22. Final go/no-go summary

The project is ready to move to another computer for **Sim2Sim reproduction and
read-only shadow implementation**. It is not ready for an end-to-end learned
policy on the physical G1.

The next physical milestone is not 鈥渞un `model.zip`.鈥?It is:

```text
verified destination inventory
-> exact Sim2Sim reproduction
-> hardware-envelope resampling
-> read-only full-sequence shadow
-> live-pose ownership smoke
-> bounded nominal free-space trajectory
-> calibrated empty-cup trial
-> deployable-observation Recovery policy later
```

No step should silently relax a failed gate, change FSM, clamp a live cup pose,
or substitute unavailable contact information.
