# Expert-prior training results

These results use the empty `0.1547 kg` cup, fixed `0.28 m`
waist-front-to-table-near-edge clearance, and uniform planar cup jitter of
`+/-0.0005 m`.  Success means bilateral contact, at least `0.10 m` lift, and a
stable table put-back while the cup is still held.  Independent release is not
part of this stage.

## Seeded evaluation

| Candidate | Seed 73 | Seed 137 | Combined | Decision |
|---|---:|---:|---:|---|
| zero-residual expert prior | 16/64 | 25/128 | 41/192 (21.4%) | reference |
| Stage1c 100k intermediate | 18/64 | 40/128 | 58/192 (30.2%) | best research checkpoint; not accepted |
| Stage1c 500k final | 13/64 | not run | 13/64 (20.3%) | rejected |
| Stage1d low-noise fine-tune | not run | 30/128 | 30/128 (23.4%) | rejected |

Best research checkpoint:

```text
logs/expert_stage1c_retry_500k/model_100000_steps.zip
```

The combined gain over the reference is 17 additional successes in 192 paired
evaluation episodes, but the absolute success rate is only 30.2%.  It therefore
does not pass the minimum 80% narrow-stage gate and must not be deployed on the
physical G1.

## Interpretation

- The phase-aligned demonstration prior consistently reaches bilateral contact
  and lifts approximately `0.172 m`; most failures occur while lowering and
  placing the cup upright.
- Continuing the first PPO run from 100k to 500k reduced seeded success.  A high
  training return or later checkpoint is therefore not a valid selection rule.
- Resuming the best checkpoint with learning rate `1e-5` and exploration
  `log_std=-4.2` produced stable KL updates but did not improve held-out success.
- The next policy iteration should first learn geometry-conditioned corrections
  from demonstrations that include synchronized cup/table pose.  PPO can then
  be used as a smaller residual robustness stage.
- The current recordings contain no exact per-episode clearance/cup pose and no
  filled-cup demonstration.  Widening to `0.25-0.31 m` or the `0.4491 kg` cup is
  not justified yet.

All rejected checkpoints are retained for reproducibility, not promotion.
