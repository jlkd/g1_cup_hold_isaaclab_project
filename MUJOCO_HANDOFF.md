# Portable G1 cup-retrieval MuJoCo handoff

This package reproduces the selected **simulation-only** G1 cup task without
Isaac Lab. It contains the fixed-pelvis MuJoCo scene, the contact-optimized
DMP-IK arm plan, the v2-to-v3 Recovery PPO training lineage, the selected v3
checkpoint, regression tests, and the held-out reports.

It contains no Unitree DDS publisher and cannot command a physical robot.

## Selected task and parameters

- Robot: Unitree G1 29-DOF model, pelvis fixed at world `Z=0.740 m`.
- Policy action: 14 arm-joint residuals, hard-bounded to `+/-0.03 rad`.
- Policy observation: 62 values including phase, arm tracking error and
  velocity, cup pose/twist, bilateral contact forces, task flags, cup mass,
  and the previous residual action.
- Physics/control: MuJoCo at `120 Hz`; policy at `20 Hz`.
- Table: `0.55 x 0.65 x 0.028 m`, top at `0.745 m`.
- Cup: `0.225 m` tall; lower/hold/lid diameters `0.070/0.080/0.095 m`.
- Cup masses: empty `0.1547 kg`; filled `0.4491 kg`.
- Rubber-hand/cup friction screening: `0.80`, `0.87`, and `0.94`.
- Nominal cup center: `X=0.430 m`, `Y=0.0275 m`.
- Selected-stage planar spawn jitter: `+/-0.0005 m`.
- Success: bilateral contact, at least `0.10 m` lift, uprightness above
  `0.85`, cup speed below `0.25 m/s`, a `0.30 s` stable interval, no non-hand
  robot contact, then lower/return/release. The released cup need not remain
  standing.
- Maximum accepted hand-cup penetration: `0.006 m`.

The selected held-out result is v3 Recovery `143/144` versus nominal
`120/144`. A simulated selector that uses Recovery for a known empty cup and
nominal control for a known filled cup gives `144/144`. At `+/-5 mm` jitter,
Recovery regressed to `93/96` versus nominal `96/96`, so the selected policy is
only a narrow-stage result and is not approved for physical deployment.

## Install on the second computer

Use Linux x86_64 and Python 3.12 for the closest match. A GPU, CUDA, Isaac Sim,
and Isaac Lab are not required for this package.

```bash
tar -xzf g1_cup_hold_mujoco_handoff_20260729.tar.gz
cd g1_cup_hold_mujoco_handoff_20260729

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-mujoco-lock.txt
```

The original machine used `torch 2.11.0+cu128`; CPU replay and training do not
need that CUDA build. An interactive viewer additionally needs a working
X11/Wayland display and OpenGL/GLFW.

## Verify the copied package

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/verify_mujoco_handoff.py

python -m pytest -q \
  tests/test_sim2sim_pipeline.py \
  tests/test_mujoco_recovery.py \
  tests/test_material_friction.py \
  tests/test_contact_path_optimization.py
```

`verify_mujoco_handoff.py` checks every packaged SHA-256 digest, loads the
selected plan and checkpoint, compiles the portable G1 model with its bundled
meshes, and performs a recovery-environment step. Add `--full-episode` for a
headless complete retrieval/lower/return/release smoke episode.

## View the selected behavior

Empty cup: the mass-gated controller selects v3 Recovery.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/play_mujoco_recovery.py \
  --controller mass-gated \
  --cup-mass empty \
  --friction 0.80 \
  --cup-jitter 0.0005 \
  --episodes 1
```

Filled cup: the selected mass-gated controller uses the nominal plan.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/play_mujoco_recovery.py \
  --controller mass-gated \
  --cup-mass filled \
  --friction 0.87 \
  --cup-jitter 0.0005 \
  --episodes 1
```

For a visual A/B test, repeat the same seed and physical condition with
`--controller baseline` and `--controller recovery`.

## Re-run the authoritative comparison

Use a new output filename so the packaged evidence remains unchanged.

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

## Reproduce the two-stage Recovery training

Stage v2 starts from a zero-output PPO residual policy:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
env -u PYTHONPATH -u LD_LIBRARY_PATH \
python scripts/train_mujoco_recovery.py \
  --plan assets/generated/dmp_ik_retrieval_cem_material_robust.npz \
  --total-timesteps 100000 \
  --num-envs 4 \
  --seed 573 \
  --cup-jitter 0.0005 \
  --randomize-cup-mass \
  --randomize-hand-cup-friction \
  --friction-low 0.80 \
  --friction-high 0.94 \
  --residual-limit-rad 0.03 \
  --learning-rate 0.0003 \
  --initial-log-std -2.5 \
  --max-contact-penetration 0.006 \
  --output logs/reproduced_recovery_v2 \
  --device cpu
```

Stage v3 fine-tunes that new v2 model with lower learning rate and exploration:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
env -u PYTHONPATH -u LD_LIBRARY_PATH \
python scripts/train_mujoco_recovery.py \
  --checkpoint logs/reproduced_recovery_v2/model.zip \
  --plan assets/generated/dmp_ik_retrieval_cem_material_robust.npz \
  --total-timesteps 100000 \
  --num-envs 4 \
  --seed 6573 \
  --cup-jitter 0.0005 \
  --randomize-cup-mass \
  --randomize-hand-cup-friction \
  --friction-low 0.80 \
  --friction-high 0.94 \
  --residual-limit-rad 0.03 \
  --learning-rate 0.0001 \
  --initial-log-std -3.0 \
  --max-contact-penetration 0.006 \
  --output logs/reproduced_recovery_v3 \
  --device cpu
```

The pinned versions, seeds, task source, plan, meshes, and parent checkpoint are
all preserved. Checkpoint replay should be stable, but retraining is not
guaranteed to be bit-identical across CPU models, BLAS implementations, or
operating systems.

## Important files

- `sim2sim/mujoco_replay.py`: constructs the robot, table, compound cup,
  actuators, contacts, friction pairs, and task metrics.
- `sim2sim/recovery_env.py`: 62-observation/14-action Gymnasium environment and
  bounded residual handoff into nominal lower/return/release.
- `scripts/train_mujoco_recovery.py`: SB3 PPO trainer.
- `scripts/compare_mujoco_recovery.py`: common-seed nominal-versus-Recovery
  material matrix.
- `scripts/play_mujoco_recovery.py`: interactive baseline, Recovery, or
  mass-gated player.
- `assets/generated/dmp_ik_retrieval_cem_material_robust.npz`: selected nominal
  arm plan beneath Recovery.
- `assets/generated/expert_reach_prior.json`: task timing and initial joint
  state used by the environment.
- `logs/mujoco_recovery_retrieval_material_v2/model.zip`: v3 parent checkpoint.
- `logs/mujoco_recovery_retrieval_material_v3_safe/model.zip`: selected policy.
- `outputs/sim2sim/recovery_retrieval_material_v3_safe_final_comparison.json`:
  authoritative held-out evidence.
- `MANIFEST.sha256`: digest of every file inside the handoff.
- `REFERENCE_ENVIRONMENT.json`: source-machine software reference.

The raw 550 MB demonstrations, Isaac Lab runtime, YOLO/RealSense dashboard,
Unitree control programs, caches, TensorBoard events, rejected checkpoints, and
intermediate checkpoint snapshots are intentionally excluded.
