# RUN_COMMANDS — V17-SIM2SIM-C01

All commands run from `<WORKSPACE_ROOT>/autorobot_v17` using existing `env_isaaclab` Python (no installs, no host changes).
The native package forces `TMPDIR/TEMP/TMP`, XDG/Torch/Matplotlib/MuJoCo caches, bytecode prefix and all extension/warp/triton caches inside `<WORKSPACE_ROOT>/autorobot_v17/.cache/sim2sim/` and sets `CUDA_VISIBLE_DEVICES=""`, `MUJOCO_GL=glfw`, `LIBGL_ALWAYS_SOFTWARE=1`, `GALLIUM_DRIVER=llvmpipe`, single-thread BLAS/torch.

```bash
cd <WORKSPACE_ROOT>/autorobot_v17
python tests/test_sim2sim_cpu.py
python -m autorobot_v17.run_sim2sim stage audit
python -m autorobot_v17.run_sim2sim stage stage_a
python -m autorobot_v17.run_sim2sim stage stage_b
python -m autorobot_v17.run_sim2sim stage freeze
python -m autorobot_v17.run_sim2sim stage diagnostics
python -m autorobot_v17.run_sim2sim stage primary_headless
python -m autorobot_v17.run_sim2sim stage videos
python -m autorobot_v17.run_sim2sim stage report
# reproducible single-case CLI (headless or direct closed-loop video):
python -m autorobot_v17.run_sim2sim run-case --case-id back_171003 --manifest configs/manifest_frozen_sim2sim.json --headless
python -m autorobot_v17.run_sim2sim run-case --case-id back_171003 --manifest configs/manifest_frozen_sim2sim.json --video-out output/V17-SIM2SIM-C01/videos/back_recovery_full_sequence.mp4
python -m autorobot_v17.run_sim2sim run-case --case-id fresh_c03_side_right_c03_holdout_learned_side_right_001 --fresh-c03-right --manifest configs/manifest_frozen_sim2sim.json --headless
```
Interactive local viewer (optional, not used for measured results/videos; local GUI only): MuJoCo `mujoco.viewer.launch_passive` can load `autorobot_v17/sim2sim/assets/go2_native/scene.xml`; no scripted viewer is needed for closure.
