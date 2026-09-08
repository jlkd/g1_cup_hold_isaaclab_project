# MuJoCo contact-recovery comparison

This experiment adds a bounded, state-feedback PPO residual to the
contact-optimized DMP-IK plan. It is simulation-only and cannot publish
Unitree commands.

## Task contract

Success requires both parts of the task:

1. Before `lower_start`, maintain bilateral rubber-hand contact, lift the cup
   at least `0.10 m`, keep uprightness above `0.85`, keep cup speed below
   `0.25 m/s`, avoid non-hand robot contact, and hold these conditions for
   `0.30 s`.
2. Continue the trajectory through lower, return-to-original-area, and release.

The cup does **not** have to remain standing after release, and final pose error
is diagnostic only. Hand-cup penetration must remain below `0.006 m`. Cup-table
penetration after the released cup falls is reported separately and is not the
hand safety gate.

The model uses explicit hand-cup contact pairs. The sensitivity range is
`mu=0.80..0.94`, with measured cup masses `0.1547 kg` and `0.4491 kg`. These
coefficients are assumptions for simulation screening, not physical
calibration.

## Selected artifacts

- nominal plan:
  `assets/generated/dmp_ik_retrieval_cem_material_robust.npz`
- selected narrow-recovery checkpoint:
  `logs/mujoco_recovery_retrieval_material_v3_safe/model.zip`
- final held-out report:
  `outputs/sim2sim/recovery_retrieval_material_v3_safe_final_comparison.json`
- `+/-5 mm` pressure test:
  `outputs/sim2sim/recovery_retrieval_material_v3_safe_jitter5mm_prefade.json`

The PPO action is a 14-joint correction limited to `+/-0.03 rad`. PPO is active
only through retrieval. Its final correction fades smoothly to zero before
`lower_start`; lower/return/release are nominal commands.

## Reproduce the final comparison

```bash
cd ~/g1_cup_hold_isaaclab_project
source ~/env_isaaclab/bin/activate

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
  --output outputs/sim2sim/recovery_retrieval_material_v3_safe_final_comparison.json
```

## Visualize one complete episode

The comparison command is intentionally headless. Use the dedicated player to
watch retrieval, lowering, return, and release in real time:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
env -u PYTHONPATH -u LD_LIBRARY_PATH \
python scripts/play_mujoco_recovery.py \
  --controller mass-gated \
  --cup-mass empty \
  --friction 0.80 \
  --cup-jitter 0.0005 \
  --episodes 1
```

For a direct visual A/B comparison, run once with `--controller baseline` and
once with `--controller recovery`, keeping mass, friction, jitter, and seed
unchanged.

## Result

All conditions use the same 24 cup-spawn seeds and run through release.

| Condition (`+/-0.5 mm`) | Nominal | v3 Recovery |
|---|---:|---:|
| empty, `mu=0.80` | 0/24 | 24/24 |
| empty, `mu=0.87` | 24/24 | 24/24 |
| empty, `mu=0.94` | 24/24 | 24/24 |
| filled, `mu=0.80` | 24/24 | 24/24 |
| filled, `mu=0.87` | 24/24 | 23/24 |
| filled, `mu=0.94` | 24/24 | 24/24 |
| **total** | **120/144 (83.3%)** | **143/144 (99.3%)** |

The largest observed hand-cup penetration in the earlier 144-episode v3 safety
audit was `0.00376 m`, below the `0.006 m` gate. The one failure in the final
seed set occurred during lowering and was rejected by that same penetration
gate.

The safest simulated selector is mass-gated: v3 for configured empty-cup tasks
and nominal for configured filled-cup tasks. On this held-out set that gives
`144/144`. This selector requires the payload variant to be known; it is not a
general real-robot mass estimator.

The `+/-5 mm`, `mu=0.94` pressure test gave v3 `93/96` versus nominal `96/96`.
Therefore v3 is promoted only for the narrow `+/-0.5 mm` simulated stage. A
wide-jitter v4 fine-tune regressed and is rejected.

## Decision

The contact-optimized nominal plus the mass-gated narrow v3 selector is the
selected simulation result. It is **not approved for physical deployment**.
Real use still needs hand-cup friction calibration, a payload/mass decision,
real contact-force sensing, perception uncertainty gates, and low-gain guarded
robot trials.
