# REPRODUCIBILITY_AUDIT — V17-SIM2SIM-C01

Generated: 2027-01-02T06:41:03.450567+00:00

## Enforcement and isolation
- Wall-clock cap 7200 s; ledger `resource_ledger.jsonl` is append-only with stage starts/ends, heartbeat state in `state.json`/`PROGRESS.md` every ~20 s.
- Renderer: Mesa llvmpipe software CPU via hidden GLFW; no EGL/GPU context created. Verified renderer string in `stage_a/runtime_isolation.json` (`llvmpipe (LLVM 15.0.7, 256 bits)`). RTX 3090 and RTX 5080 were never used for physics, inference or rendering; GPU time used = 0 s of approved 600 s.
- All controllable caches/temp/bytecode were forcibly set inside `<WORKSPACE_ROOT>/autorobot_v17/.cache/sim2sim/` at package import; emitted env snapshot in `audits/environment.json`; subprocess check confirms no isaaclab/omni/kit/newton/warp/mjx modules and `torch.cuda.is_available() == False`.
- Existing prior outputs and v17 code/configs preserved: snapshot `snapshots/previous_snapshot.json` with 951 files; close verification unchanged=True.
- Source weights/spec hashes: all expected hashes match (`audits/external_hashes.json`); v17 default registry unchanged and KEEP_POSE default registry entry not modified (campaign-only override in runtime).
- No installs, no host changes, no training/fine-tuning/parameter search, no policy promotion, no DLC execution, no paid API.

## Stage gates
- Stage A model/physics/actuator/contact: all_pass=True; details `audits/stage_a.json`, `stage_a/*.json`.
- Stage B actor/scheduler parity: all_pass=True; tolerance 1e-5 FP32; details `actor_parity/*.json`, `scheduler_parity/scheduler.json`.
- Frozen manifest before measured transfer: SHA-256 `a24383273c40b7454fb33b6f65792697c8b901e2a6ba30e2557945b3d674683f`; verified match=True.
- Unit tests: all_pass=True (`audits/cpu_unit_tests.json`).
- Post-freeze measured primary/videos/diagnostics run with same frozen implementation; pre-freeze implementation smoke runs documented in `EXPERIMENT_LOG.md` and not counted as measured transfer.
- Video verification all_ok=True (`videos/video_verification.json`): three required files present, 1280x720, 30 fps, H.264 yuv420p, decodable, uncut, provenance hashes match, truthful failures retained.
- Required artifacts missing: `[]`.
- Close audit all_pass=True (`audits/audit_at_close.json`).
- Background jobs: none; current process exits after report; ledger active marker removed by stage context manager.

## Reproduce
See `RUN_COMMANDS.md`. The native runtime can be launched without importing Isaac Lab/Omniverse/Kit; it needs existing `env_isaaclab` Python with MuJoCo, NumPy, PyTorch (CPU), ffmpeg/ffprobe and PIL. Existing source checkpoints are read-only hashed inputs.
