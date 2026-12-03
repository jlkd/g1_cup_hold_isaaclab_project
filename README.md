# G1 expert-prior cup manipulation in Isaac Lab

> **来源与范围**：任务定义、专家先验、残差策略、评测与文档由本人完成；运行依赖 Isaac Lab / PhysX、Stable-Baselines3 与 Unitree G1 模型资产（各自遵循上游许可）。所有结果均为仿真结果，没有 checkpoint 通过实机部署验证。


This project converts manually taught Unitree G1 trajectories into a verified,
phase-aligned motion prior and trains a residual SB3 PPO policy in Isaac Lab.
The current MuJoCo task is reach, establish bilateral contact with the two
static rubber hands, retrieve the cup, then execute lower,
return-to-original-area, and release. The cup does not need to remain standing
after release. Older Isaac training artifacts used the earlier hold/put-back
contract and are retained as historical experiments.

The current expert task has a `71`-value observation and `14` arm actions. Waist
and lower-body joints are controller-owned/fixed in this stage; the recorded
waist motion is retained for analysis but is not a policy action. This is a
simulation project and no checkpoint here is approved for physical deployment.

The newer hybrid comparison adds cup-conditioned DMP, fixed-waist dual-arm IK,
scene-conditioned behavior cloning, and DAgger. In the narrow simulated stage,
the verified DMP-IK reference and bounded learned-residual variants substantially
outperform the older PPO prior, while standalone BC/DAgger are rejected. See
[`HYBRID_METHOD_COMPARISON.md`](HYBRID_METHOD_COMPARISON.md) for exact results,
commands, perception-scene validation, and remaining real-robot gates.

The independent MuJoCo replay now contains a contact/material-optimized plan.
See [`SIM2SIM.md`](SIM2SIM.md) for the matched model, commands and measured
empty/filled results. The old DMP failed its corrected collision audit; the
contact-optimized plan reached `65/72` on the first independent material
matrix. The selected narrow Recovery PPO reaches `143/144`, while a simulated
mass-gated Recovery/nominal selector reaches `144/144`. Exact gates and the
unresolved wide-jitter limitation are documented in
[`RECOVERY_COMPARISON.md`](RECOVERY_COMPARISON.md).

## Verified data

Raw recordings are stored at `~/g1_expert_data/reach_hold_lift` and are treated
as immutable. The derived v2 export contains 56 verified episodes:

- 28 nominal successes used for the main robust median prior;
- 6 low-lift successes retained separately;
- 10 labeled failures;
- 7 pose-unknown, 2 unphased, 2 phase-ambiguous and 1 smoke-test episode excluded
  from the nominal prior.

The old `lift_apex` event actually marked the start of lowering/put-back. The v2
index preserves the raw label and canonically maps it to `lower_start`. The
reported `0.25-0.31 m` waist-to-table clearance is a session range for simulation
randomization, not an exact per-episode cup pose. See
[`DATA_COLLECTION_PROTOCOL.md`](DATA_COLLECTION_PROTOCOL.md) before collecting
or relabeling more demonstrations.

## Current physical model

- Table: `0.55 x 0.65 x 0.028 m`, top near `0.745 m`.
- Cup: `0.225 m` tall, `0.070 m` lower diameter, `0.080 m` holding-band
  diameter, and `0.095 m` lid diameter.
- Measured cup assets: empty `0.1547 kg`, filled `0.4491 kg`.
- Table, all cup sections and both static rubber hands have collision geometry.
- Curriculum clearance interval: waist front to table near edge
  `0.25-0.31 m`; training starts at the fixed `0.28 m` nominal setup.

## Setup and data validation

```bash
cd ~/g1_cup_hold_isaaclab_project
source ~/env_isaaclab/bin/activate
python -m pip install -e source/g1_cup_hold_isaaclab

python scripts/build_expert_dataset.py --validate_only
```

`build_expert_dataset.py` refuses to overwrite an existing export. To rebuild,
choose a new versioned output rather than deleting v2:

```bash
python scripts/build_expert_dataset.py \
  --output assets/generated/expert_dataset_v3

python scripts/calibrate_expert_prior.py \
  --expert assets/generated/expert_dataset_v3/expert_motion_prior.npz \
  --output assets/generated/expert_reach_prior_v3.json
```

## Validate the expert prior

Nominal visual replay:

```bash
python scripts/play_expert.py \
  --zero_residual \
  --num_envs 1 \
  --episodes 3 \
  --table_clearance 0.28 \
  --cup_jitter 0.0005 \
  --realtime \
  --diagnostics \
  --device cuda:0 \
  --viz kit
```

Seeded non-visual evaluation:

```bash
python scripts/play_expert.py \
  --zero_residual \
  --num_envs 32 \
  --episodes 64 \
  --seed 73 \
  --table_clearance 0.28 \
  --cup_jitter 0.0005 \
  --device cuda:0 \
  --viz none
```

## Train residual PPO

Start with fixed nominal geometry and small jitter. When `--output` is omitted,
the trainer creates a timestamped run directory and prints its `FINAL_MODEL`
path:

```bash
python scripts/train_expert.py \
  --num_envs 32 \
  --total_timesteps 500000 \
  --seed 73 \
  --table_clearance_min 0.28 \
  --table_clearance_max 0.28 \
  --cup_jitter 0.0005 \
  --device cuda:0 \
  --viz none
```

Evaluate a checkpoint with the same controlled geometry before widening the
curriculum:

```bash
python scripts/play_expert.py \
  --checkpoint /path/printed/as/FINAL_MODEL.zip \
  --num_envs 32 \
  --episodes 64 \
  --seed 73 \
  --table_clearance 0.28 \
  --cup_jitter 0.0005 \
  --device cuda:0 \
  --viz none
```

Do not treat the presence of `model.zip` or a high episode return as acceptance.
Promote a learned checkpoint only when its seeded task success exceeds the
zero-residual baseline on held-out trials. Widen jitter and clearance in separate
stages, ending with the full measured `0.25-0.31 m` interval.

## Current result

The best research checkpoint is
`logs/expert_stage1c_retry_500k/model_100000_steps.zip`. Across two seeded narrow
stage evaluations it achieved `58/192` successes (30.2%), versus `41/192`
(21.4%) for the zero-residual expert prior. It is an improvement, but it fails
the 80% stage gate and is not approved for robot deployment. The 500k final
checkpoint and a low-noise fine-tune both regressed and are explicitly rejected.
See [`TRAINING_RESULTS.md`](TRAINING_RESULTS.md) for the comparison.

## Project map

- `scripts/build_expert_dataset.py`: verifies hashes/shapes, classifies episodes,
  applies the phase correction and builds robust nominal/low-lift priors.
- `assets/generated/expert_dataset_v2/`: immutable-source-derived index,
  manifests and motion-prior arrays.
- `scripts/calibrate_expert_prior.py`: retargets the demonstrated arm motion to
  the collision-aware simulated table/cup setup.
- `assets/generated/expert_reach_prior.json`: dense 14-arm expert prior.
- `source/g1_cup_hold_isaaclab/.../g1_cup_expert_env_cfg.py`: current scene,
  action/observation contract and curriculum parameters.
- `source/g1_cup_hold_isaaclab/.../g1_cup_expert_env.py`: residual control,
  rewards, termination and task metrics.
- `scripts/train_expert.py`: current PPO training entry point.
- `scripts/play_expert.py`: zero-residual or checkpoint evaluation.
- `assets/generated/measured_cup_empty.urdf` and
  `assets/generated/measured_cup_filled.urdf`: measured-mass cup assets.
- `tests/test_generated_assets.py`: fast asset, export and prior-contract tests.
- `scripts/audit_dmp_ik_plan.py`: joint-limit and command-rate audit for the
  absolute DMP-IK plan.
- `scripts/play_mujoco_dmp.py`: independent MuJoCo replay and trace generator.
- `scripts/run_sim2sim_matrix.py`: empty, filled and robustness Sim2Sim matrix.
- `sim2sim/`: MuJoCo model builder, success evaluator and plan-audit library.

The older `scripts/train.py`, `scripts/play.py`, `hold_prior.json`, and
`g1_cup_hold_env*` files implement the earlier squeeze-and-lift task. They are
retained for reproducibility but are not the current expert-reach entry points.
