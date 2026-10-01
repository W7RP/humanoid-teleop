# Provenance

Vendored without modification from MuJoCo Menagerie:

- Repository: https://github.com/google-deepmind/mujoco_menagerie
- Directory: `unitree_g1/`
- Commit: `4d038b3feae26ec82b46a4d586379114012a8ac7` (fetched 2026-10-01)
- License: BSD-3-Clause, Unitree Robotics (see `LICENSE`)

Only `g1.xml` (the 29-DOF model without dexterous hands) and the 35 meshes it
references were copied; the hand, MJX variants and preview images were left out.

All changes this project needs are applied in code at load time
(`src/humanoid_teleop/simulation/robot.py`), so this directory can be
refreshed from upstream by re-copying. See `docs/robot_model.md`.
