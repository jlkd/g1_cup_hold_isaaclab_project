# Curated source backup scope

Prepared 2026-09-08 from `/home/jykd/g1_cup_hold_isaaclab_project` for a private project-source backup.
Original files were not changed. No commits, uploads, services, training or robot
commands were performed by this staging step.

## Included

Isaac task source, hybrid control/learning, sim2sim tooling, tests, scripts, asset builder, method documents and MuJoCo dependency lock are preserved. Generated learning state and raw demonstrations are excluded.

## Deliberately excluded or external assets

- `/home/jykd/g1_cup_hold_isaaclab_project/assets/generated/`: derived robot/cup assets, expert datasets/priors and optimized plans omitted. Source builders remain in `assets/build_assets.py` and `scripts/build_expert_dataset.py`; some outputs require private expert recordings and cannot be restored from source alone.
- `/home/jykd/g1_cup_hold_isaaclab_project/logs/` and `outputs/`: training checkpoints, demonstrations/aggregates and generated evaluation evidence omitted.
- `/home/jykd/g1_expert_data/reach_hold_lift`: private source recordings intentionally not uploaded; no public download URL exists.

## Upstream / restoration references

External G1 asset input: `/home/jykd/unitree_rl_gym/resources/robots/g1_description/g1_29dof_rev_1_0.urdf` and referenced meshes; https://github.com/jlkd/unitree_rl_gym.git at observed base `8d4a1a5be13807577ce9876e0cc8cb8261f43d99`.

Isaac Lab: `/home/jykd/IsaacLab`, https://github.com/isaac-sim/IsaacLab.git at observed base `ffff603eafc6b74264a5261cc0183d6a65390d78`. Upstream/local-modification backups are separate; this does not embed the installed Isaac environment.

Base commits above are reference pins, not proof that every external working-tree
change has already been backed up. Keep this repository private until the final
staged-content secret review is complete. Original project source is preserved;
only this scope note and backup-ignore rules are newly added.

