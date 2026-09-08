# DMP, behavior cloning, and DAgger comparison

This stage evaluates one control hierarchy for the measured two-hand cup task:

1. a cup-conditioned Cartesian DMP supplies the demonstrated motion shape;
2. fixed-waist dual-arm IK converts it to a verified absolute 14-joint plan;
3. behavior cloning (BC) learns 100 ms joint corrections from scene and robot
   state;
4. DAgger adds oracle labels on states visited by the learner;
5. learned outputs are evaluated both alone and as bounded corrections around
   the verified DMP-IK plan.

Every artifact in this document is simulation-only and has
`deployment_approved=false`. None publishes Unitree commands.

## Current result

The controlled nominal Isaac condition uses seed 73, a `0.1547 kg` empty cup,
cup center `(0.430, 0.0275, 0.1175) m`, `0.28 m` table clearance, and
`+/-0.0005 m` planar jitter.

| Controller | Success | Interpretation |
|---|---:|---|
| historic expert prior | 52/192 (27.1%) | reference only |
| DMP-IK absolute plan | 189/192 (98.4%) | strong deterministic simulation reference |
| standalone scene-conditioned BC | 0/64 (0.0%) | rejected as a standalone controller |
| BC correction bounded around DMP-IK | 187/192 (97.4%) | viable research ablation; no evidence it improves DMP-IK |
| standalone DAgger MLP | 0/12 (0.0%) | rejected as a standalone controller |
| DAgger correction bounded around DMP-IK | 191/192 (99.5%) | best observed rate, but not proof of superiority |

The residual evaluations use a learned blend of `0.20` and clip every learned
joint correction to `+/-0.03 rad` around DMP-IK. The methods have unequal trial
counts and share a seed; aggregate reports do not preserve paired episode
outcomes. Marginal confidence intervals therefore describe uncertainty within
each run but cannot establish that 191/192 is statistically better than
189/192. Generate the auditable intervals and table with:

```bash
cd ~/g1_cup_hold_isaaclab_project
python3 scripts/summarize_hybrid_comparison.py
```

The generated files are `logs/hybrid_compare/comparison_summary.json` and
`logs/hybrid_compare/comparison_summary.md`. Filled-cup reports are classified
separately rather than pooled with empty-cup trials.

Two additional checks now bound this result:

| Condition | DMP-IK | BC bounded residual | DAgger bounded residual |
|---|---:|---:|---:|
| filled rigid cup, 449.1 g, nominal, seed 73 | 192/192 | 192/192 | 192/192 |
| empty cup, +/-5 mm planar jitter, seed 137 | 190/192 | 189/192 | 190/192 |

The filled model changes rigid mass and inertia only; it does not model water
sloshing. The 5 mm stress test also shows no demonstrated success advantage for
BC or DAgger over DMP-IK. Learned policies remain useful research corrections,
not replacements for the verified reference.

## Rebuild the offline pipeline

Activate the Isaac Lab environment for Pinocchio and the project package:

```bash
cd ~/g1_cup_hold_isaaclab_project
source ~/env_isaaclab/bin/activate
python -m pip install -e source/g1_cup_hold_isaaclab
```

Build a reachable DMP-IK reference at the nominal cup center:

```bash
python scripts/build_dmp_ik_plan.py \
  --cup-x 0.430 --cup-y 0.0275 --cup-z 0.1175 \
  --output assets/generated/dmp_ik_nominal_x0430.npz \
  --report assets/generated/dmp_ik_nominal_x0430.json
```

The present fixed-waist IK audit accepts approximately `X=0.405-0.435 m` for
the tested lateral range. A live estimate near `X=0.478 m` must not be silently
clamped: stage the robot roughly `0.048 m` closer, reacquire RGB-D, and rerun
the reachability gate.

The planner accepts a versioned RGB-D/YOLO `SceneSpec`, but the current passive
dashboard does not yet export that complete payload to disk. Do not copy a
placeholder such as `/path/to/scene_spec.json`. Once a real snapshot exporter
has produced a file, the stricter invocation is:

```bash
python scripts/build_dmp_ik_plan.py \
  --scene-json /path/to/scene_spec.json \
  --output assets/generated/live_scene_plan.npz \
  --report assets/generated/live_scene_plan.json
```

This path rejects stale depth/waist state, low confidence, provisional
extrinsics, table-height inconsistencies, and out-of-reach cup locations before
IK. It treats the dashboard output as a measured upper-lid point and derives
the upright cup center by subtracting half the measured cup height.

Until that live snapshot bridge and an independently validated multi-pose
extrinsic calibration exist, rebuild the simulation-only nominal reference with
explicit coordinates:

```bash
python scripts/build_dmp_ik_plan.py \
  --cup-x 0.430 --cup-y 0.0275 --cup-z 0.1175 \
  --output assets/generated/dmp_ik_nominal_x0430.npz \
  --report assets/generated/dmp_ik_nominal_x0430.json
```

Build and train the scene-conditioned BC data. The 72 simulated scenes include
both measured cup masses; historical demonstrations are retained at weight
`0.25` because they lack synchronized per-frame scene pose:

```bash
python scripts/build_scene_conditioned_bc_dataset.py \
  --scenes 72 \
  --real-demo-dataset assets/generated/bc_dataset_v1 \
  --real-demo-weight 0.25 \
  --output assets/generated/bc_scene_conditioned_v2

python scripts/train_bc.py \
  --dataset assets/generated/bc_scene_conditioned_v2 \
  --output logs/bc_scene_conditioned_v2 \
  --hidden-sizes 256 256 \
  --epochs 120 --seed 73
```

Collect DAgger labels in the lightweight learner-state environment, then train
the nonlinear MLP on the aggregate. This environment validates corrective
tracking and covariate-shift plumbing; Isaac physics remains the acceptance
test for contacts, collision, cup lift, and placement.

```bash
python scripts/run_dagger.py \
  --seed-dataset assets/generated/bc_scene_conditioned_v2/dataset.npz \
  --output logs/dagger_scene_v2 \
  --iterations 4 --episodes-per-iteration 12 \
  --beta-start 0.8 --beta-decay 0.35 --beta-min 0.05 \
  --environment-factory \
    hybrid_learning.kinematic_cup_env:make_kinematic_cup_env \
  --expert-policy \
    python:hybrid_learning.kinematic_cup_env:load_dmp_ik_oracle

python scripts/train_bc.py \
  --dataset logs/dagger_scene_v2/aggregated_dataset.npz \
  --output logs/dagger_scene_v2_mlp \
  --hidden-sizes 256 256 \
  --epochs 140 --seed 137
```

## Exact Isaac evaluation commands

The following non-visual commands reproduce the three relevant controller
forms under the same nominal condition. Change `--cup-mass empty` to
`--cup-mass filled` for the measured `0.4491 kg` rigid filled-cup model and use
a distinct output filename.

To watch the current recommended simulation reference first, use one
environment and the interactive viewer:

```bash
python -u scripts/play_hybrid_methods.py \
  --method dmp-ik \
  --plan assets/generated/dmp_ik_nominal_x0430.npz \
  --num_envs 1 --episodes 3 --seed 73 --realtime \
  --table_clearance 0.28 --cup_x 0.430 --cup-y 0.0275 \
  --cup_jitter 0.0005 --cup-mass empty \
  --device cuda:0 --viz kit
```

DMP-IK:

```bash
python -u scripts/play_hybrid_methods.py \
  --method dmp-ik \
  --plan assets/generated/dmp_ik_nominal_x0430.npz \
  --num_envs 64 --episodes 192 --seed 73 \
  --table_clearance 0.28 --cup_x 0.430 --cup_y 0.0275 \
  --cup_jitter 0.0005 --cup-mass empty \
  --device cuda:0 --viz none \
  --output logs/hybrid_compare/dmp_ik_empty_nominal_192.json
```

Standalone BC, followed by its bounded-residual form:

```bash
python -u scripts/play_hybrid_methods.py \
  --method bc --policy logs/bc_scene_conditioned_v1/model.npz \
  --scene_features sim-observed --policy_hz 20 \
  --num_envs 64 --episodes 192 --seed 73 \
  --table_clearance 0.28 --cup_x 0.430 --cup_y 0.0275 \
  --cup_jitter 0.0005 --cup-mass empty \
  --device cuda:0 --viz none \
  --output logs/hybrid_compare/bc_standalone_empty_nominal_192.json

python -u scripts/play_hybrid_methods.py \
  --method bc --policy logs/bc_scene_conditioned_v1/model.npz \
  --scene_features sim-observed --policy_hz 20 \
  --reference_plan assets/generated/dmp_ik_nominal_x0430.npz \
  --learned_blend 0.20 --max_reference_residual_rad 0.03 \
  --num_envs 64 --episodes 192 --seed 73 \
  --table_clearance 0.28 --cup_x 0.430 --cup_y 0.0275 \
  --cup_jitter 0.0005 --cup-mass empty \
  --device cuda:0 --viz none \
  --output logs/hybrid_compare/bc_residual_empty_nominal_192.json
```

Standalone DAgger, followed by its bounded-residual form:

```bash
python -u scripts/play_hybrid_methods.py \
  --method dagger --policy bc:logs/dagger_scene_v1_mlp/model.npz \
  --scene_features sim-observed --policy_hz 20 \
  --num_envs 64 --episodes 192 --seed 73 \
  --table_clearance 0.28 --cup_x 0.430 --cup_y 0.0275 \
  --cup_jitter 0.0005 --cup-mass empty \
  --device cuda:0 --viz none \
  --output logs/hybrid_compare/dagger_standalone_empty_nominal_192.json

python -u scripts/play_hybrid_methods.py \
  --method dagger --policy bc:logs/dagger_scene_v1_mlp/model.npz \
  --scene_features sim-observed --policy_hz 20 \
  --reference_plan assets/generated/dmp_ik_nominal_x0430.npz \
  --learned_blend 0.20 --max_reference_residual_rad 0.03 \
  --num_envs 64 --episodes 192 --seed 73 \
  --table_clearance 0.28 --cup_x 0.430 --cup_y 0.0275 \
  --cup_jitter 0.0005 --cup-mass empty \
  --device cuda:0 --viz none \
  --output logs/hybrid_compare/dagger_residual_empty_nominal_192.json
```

## Why ACT, Diffusion Policy, and offline RL are deferred

ACT and Diffusion Policy are sequence policies. The present expert recordings
contain joint telemetry and phase labels, but not time-synchronized RGB,
metric depth, YOLO cup coordinates, table pose, and the exact action executed at
each frame. Training a visual sequence policy now would either invent scene
history or teach correlations from static placeholder coordinates. Collect
synchronized observation/action sequences first, with monotonic timestamps,
camera calibration version, cup mass, commanded and measured joints, and
success/failure labels.

Offline RL additionally needs meaningful coverage of failures, corrections,
and recovery actions. The existing failures are useful for analysis but do not
provide enough action-supported recovery transitions to estimate which unseen
actions are safe. Add deliberate near-miss, lost-contact, slip, occlusion, and
safe-abort/recovery demonstrations before considering conservative offline RL.

Until those data exist, the defensible controller is the verified DMP-IK plan
with any learned correction tightly bounded and separately ablated. Before a
physical shadow test, also require multi-pose camera-to-base calibration, fresh
cup/table coordinates, action-rate and impedance checks, filled-cup/slosh
validation, collision-distance gates, and a non-commanding replay audit.
