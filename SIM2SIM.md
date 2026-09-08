# G1 DMP-IK Isaac-to-MuJoCo Sim2Sim

This stage replays absolute 14-arm-joint plans in an independent MuJoCo model.
It is an engine-transfer test, not a Unitree command publisher.

## Matched model

- fixed pelvis at world `Z=0.740 m`;
- `120 Hz` MuJoCo physics and position-PD arm actuators;
- active URDF collision geometry only;
- `0.55 x 0.65 x 0.028 m` table with a `0.745 m` top;
- `0.225 m` rigid cup, with `0.1547 kg` empty and `0.4491 kg` filled variants;
- explicit rubber-hand/cup friction pairs screened at `mu=0.80, 0.87, 0.94`;
- planar cup-pose jitter and the same motion phase timing as the expert prior.

Water is represented only by rigid added mass; sloshing is not modeled.

## Current success contract

Before lowering, the controller must achieve bilateral hand contact, at least
`0.10 m` lift, uprightness above `0.85`, speed below `0.25 m/s`, zero non-hand
robot contact, and a `0.30 s` stable interval. It must then execute lower,
return-to-original-area, and release through the `release` phase.

The final cup pose and final uprightness are not success requirements. The cup
may fall after release. Recovery evaluation separately limits hand-cup
penetration to `0.006 m`.

## Current plans and results

The old plan `assets/generated/dmp_ik_nominal_x0430.npz` remains a historical
failure baseline under the corrected collision model.

The current contact/material-robust plan is:

```text
assets/generated/dmp_ik_retrieval_cem_material_robust.npz
```

Its joint-command audit passes:

- maximum target velocity: `3.830 rad/s`;
- maximum knot acceleration: `27.758 rad/s^2`;
- minimum joint-limit margin: `0.070 rad`;
- residual peak: `0.0916 rad`, RMS: `0.0164 rad`.

An initial independent 72-episode material/jitter replay produced `65/72`
retrieval-plus-sequence successes (`90.3%`) for the contact-optimized plan and
`0/72` for the old DMP. Every run reached the release phase.

The selected bounded Recovery PPO improves the final common-seed narrow test
from nominal `120/144` to `143/144`. A mass-gated simulated selector—Recovery
for known empty-cup tasks and nominal for known filled-cup tasks—gives
`144/144`. See `RECOVERY_COMPARISON.md` for exact conditions and limitations.

## Commands

Audit without launching a viewer:

```bash
cd ~/g1_cup_hold_isaaclab_project
source ~/env_isaaclab/bin/activate

env -u PYTHONPATH -u LD_LIBRARY_PATH \
python scripts/audit_dmp_ik_plan.py \
  --plan assets/generated/dmp_ik_retrieval_cem_material_robust.npz
```

Run an interactive full-sequence nominal replay:

```bash
env -u PYTHONPATH -u LD_LIBRARY_PATH \
python scripts/play_mujoco_dmp.py \
  --plan assets/generated/dmp_ik_retrieval_cem_material_robust.npz \
  --cup-mass empty \
  --cup-x 0.430 --cup-y 0.0275 \
  --cup-jitter 0.0005 \
  --hand-cup-friction 0.94 \
  --episodes 3 \
  --viz viewer \
  --realtime \
  --output outputs/sim2sim/mujoco_contact_plan_visual.json
```

Run the current Recovery comparison using the command in
`RECOVERY_COMPARISON.md`.

## Deployment status

No Sim2Sim artifact is approved for the physical G1. MuJoCo and PhysX have
different contact solvers and friction combination behavior. The simulated
coefficient range, rigid-water model, fixed pelvis, exact cup state, and
payload selector all require real validation before guarded hardware trials.
