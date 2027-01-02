"""Freeze V17-WEB-C01 browser manifest/config/panel before formal measured runs."""
from __future__ import annotations
import hashlib, json, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
OUT = ROOT / "output" / "V17-WEB-C01"

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def files_under(base: Path, exts=None, names=None):
    rows = []
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        if exts and p.suffix not in exts:
            continue
        if names and p.name not in names:
            continue
        rows.append({"path": p.relative_to(WEB).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)})
    return rows

def main():
    proto_path = ROOT / "configs/protocol_frozen_r12.json"
    proto = json.loads(proto_path.read_text())
    cases = {c["case_id"]: c for c in proto["initial_states"]["B_cases"]}
    panel = ["back_171003", "side_right_171022", "side_left_171011"]
    source_paths = [
        "AUTOROBOT_V17_BROWSER_TASK.md",
        "configs/manifest_frozen_sim2sim.json", "configs/manifest_frozen_r15.json",
        "configs/protocol_frozen_r12.json", "configs/round1_5.json",
        "autorobot_v17/sim2sim/session.py", "autorobot_v17/sim2sim/actuator.py",
        "autorobot_v17/sim2sim/runtime.py", "autorobot_v17/sim2sim/parity.py",
        "autorobot_v17/sim2sim/video.py", "autorobot_v17/adapters.py",
        "autorobot_v17/scheduler.py", "autorobot_v17/metrics.py",
        "autorobot_v17/constants.py", "autorobot_v17/r15/scheduler_r15.py",
        "autorobot_v17/r15/adapter_r15.py", "autorobot_v17/r15/protocol_r15.py",
        "autorobot_v17/r12/scheduler_r12.py", "autorobot_v17/r12/logic_r12.py",
        "autorobot_v17/r11/gate_r11.py",
        "autorobot_v17/sim2sim/assets/go2_native/scene.xml",
        "<WORKSPACE_ROOT>/autorobot_v15/src/v15skills/obs.py",
        "<WORKSPACE_ROOT>/autorobot_v15/src/v15skills/adapters.py",
        "<WORKSPACE_ROOT>/autorobot_v15/src/v15skills/geometry.py",
        "<WORKSPACE_ROOT>/autorobot_v15/src/v15skills/constants.py",
        "<WORKSPACE_ROOT>/autorobot_v15/src/v15skills_dppc_c03/adapter.py",
        "<WORKSPACE_ROOT>/autorobot_v15/src/v15skills_dppc_c03/action_codec.py",
        "<WORKSPACE_ROOT>/autorobot_v15/src/v15skills_dppc_c03/constants.py",
        "<WORKSPACE_ROOT>/autorobot_v16/output/AFR_STABILIZE_R3/policy/detector_r3.py",
        "<WORKSPACE_ROOT>/autorobot_v16/output/AFR_STABILIZE_R3/policy/detector_config.json",
        "<WORKSPACE_ROOT>/autorobot_v16/output/AFR_STABILIZE_R3/policy/learned/inference_adapter.py",
        "<WORKSPACE_ROOT>/autorobot_v16/output/AFR_STABILIZE_R3/target/target_pose.json",
        "<WORKSPACE_ROOT>/autorobot_v16/output/AFR_STABILIZE_R3/target/success_spec.json",
    ]
    source_hashes = {}
    for rel in source_paths:
        p = Path(rel) if Path(rel).is_absolute() else ROOT / rel
        source_hashes[rel] = {"exists": p.is_file(), "sha256": sha(p) if p.is_file() else None,
                              "bytes": p.stat().st_size if p.is_file() else None}
    ck_paths = {
        "WALK_DPVC": "<WORKSPACE_ROOT>/autorobot_v14/output/exp002/seed134/checkpoints/model_800.pt",
        "KEEP_POSE": "<WORKSPACE_ROOT>/autorobot_v15/output/exp008/seed193/checkpoints/model_800.pt",
        "RECOVER_BACK": "<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/back/selected_actor.pt",
        "RECOVER_LEFT": "<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/side_left/selected_actor.pt",
        "RECOVER_RIGHT": "<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/side_right/selected_actor.pt",
        "RECOVERY_STABILIZE": "<WORKSPACE_ROOT>/autorobot_v16/output/AFR_STABILIZE_R3/policy/learned/selected_actor.pt",
    }
    expected_ck = {
        "WALK_DPVC": "afc1b89cbec595b3b09c0b3c6540314b236bcf4bf1a68df5c832e50fcd925d3c",
        "KEEP_POSE": "86c41f8510401535613f77b98505ba12578b43fded9876d22ecf8e16f412f541",
        "RECOVER_BACK": "c1385fc64f712778cb06abd57806dfb0006db76fe6ff12232fd6a00e41df70fb",
        "RECOVER_LEFT": "f13ae553ecfa2d62bd0a57047bb5bce7af4ffca2117397817d0ab30e070e0a7d",
        "RECOVER_RIGHT": "c8e1f4270c4b14b8a22407dc1c5cb2797617ce4da6a4bd2db00b2e1077efaa65",
        "RECOVERY_STABILIZE": "25f2dbdfa421aae6c60ff1b2698c49d37b52c79d638d45f1b321873c46844e13",
    }
    ck = {}
    for k, p in ck_paths.items():
        actual = sha(Path(p))
        ck[k] = {"path": p, "sha256_actual": actual, "sha256_frozen_expected": expected_ck[k],
                 "hash_ok": actual == expected_ck[k]}
    chrome_ver = subprocess.run(["google-chrome", "--version"], capture_output=True, text=True).stdout.strip()
    manifest = {
        "schema": "autorobot_v17.web.browser_manifest_frozen.v1",
        "campaign": "V17-WEB-C01",
        "frozen_utc": now(),
        "status": "FROZEN_BEFORE_FORMAL_MEASURED_RUNS",
        "freeze_note": "Development/exploratory parity and smoke runs preceded this freeze; this file freezes runtime source, assets, actors, initial states, primary case panel and stage criteria before formal benchmark, paced primary, screenshot and offline runs. Any post-freeze correction must preserve this file and be recorded as a new revision.",
        "task": {"path": "AUTOROBOT_V17_BROWSER_TASK.md", "sha256": sha(ROOT / "AUTOROBOT_V17_BROWSER_TASK.md")},
        "source_hashes": source_hashes,
        "actor_checkpoints": ck,
        "actor_manifest": json.loads((WEB / "assets/models/manifest.json").read_text()),
        "initial_states": {
            "source": "configs/protocol_frozen_r12.json initial_states.B_cases (exact)",
            "protocol_sha256": sha(proto_path),
            "browser_copy_sha256": sha(WEB / "assets/config/protocol_frozen_r12.json"),
            "cases": {cid: cases[cid] for cid in panel},
            "reset_recipe": "Exact R1.2/R1.5 reset_fallen_request: roll_deg rotation, z_drop 0.12 back / 0.20 side, q_rad, zero velocities, per-case friction, 75 hold-settle ticks with clipped joint target; browser implementation validated against native initial_cases fixture.",
        },
        "model_audit": {
            "native_mujoco": "3.12.0",
            "browser_mujoco_package": "@mujoco/mujoco@4.2.0 (WASM)",
            "source_scene_xml": "autorobot_v17/sim2sim/assets/go2_native/scene.xml",
            "browser_physics_scene": "web/assets/model/scene_physics.xml",
            "physics_scene_sha256": sha(WEB / "assets/model/scene_physics.xml"),
            "visual_map_sha256": sha(WEB / "assets/config/visual_map.json"),
            "equivalence": "65 ngeom full = 32 collision/world + 33 visual-only removed; bodies/joints/actuators/inertias/limits/friction/masks/solver identical; native 100-step qpos/qvel max diff 0.0",
            "timestep_s": 0.005, "substeps_per_control": 4, "control_hz": 50,
            "known_version_difference": "WASM 4.2.0 vs native 3.12.0 contact solver numerical differences disclosed; normal/initial contact fixtures match, synthetic deep wall-penetration fixture differs; no tuning applied.",
        },
        "dependencies": {
            "node_npm_present": False,
            "decision": "static ESM/WASM bundle with pinned project-local npm tarballs unpacked under web/vendor; Python http.server for local static hosting; no build step required at runtime (build_dist.py merely copies pinned files).",
            "mujoco": {"package": "@mujoco/mujoco", "version": "4.2.0", "license": "Apache-2.0"},
            "onnxruntime": {"package": "onnxruntime-web", "version": "1.31.1", "build": "ort.wasm.min.js single-thread WASM fallback", "license": "MIT"},
            "three": {"package": "three", "version": "0.188.0", "license": "MIT"},
            "lockfile": "web/lockfile.json",
            "tarballs": json.loads((WEB / "lockfile.json").read_text()).get("tarballs", []),
            "license_files": sorted(p.name for p in (WEB / "licenses").glob("*")),
        },
        "runtime_files": {
            "entrypoints": files_under(WEB, names={"index.html", "benchmark.html", "styles.css", "README.md", "DEPENDENCIES.md", "package.json", "package-lock.json", "lockfile.json"}),
            "src": files_under(WEB / "src", exts={".js"}),
            "scripts": files_under(WEB / "scripts", exts={".py"}),
            "tests": files_under(WEB / "tests", names={"test_core.html", "test_sched.html", "test_scheduler_logic.html"}),
            "assets_models": files_under(WEB / "assets/models"),
            "assets_config": files_under(WEB / "assets/config"),
            "assets_fixtures": files_under(WEB / "assets/fixtures"),
            "assets_visual_meshes": files_under(WEB / "assets/model/meshes", exts={".obj"}),
            "assets_physics_model": [{"path": p.relative_to(WEB).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)} for p in [WEB / "assets/model/scene_physics.xml", WEB / "assets/model/LICENSE_MENAGERIE", WEB / "assets/model/README_MENAGERIE.md"]],
            "vendor_key_files": [
                {"path": p.relative_to(WEB).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)}
                for p in [WEB / "vendor/mujoco/package/mujoco.js", WEB / "vendor/mujoco/package/mujoco.wasm",
                          WEB / "vendor/ort/package/dist/ort.wasm.min.js",
                          WEB / "vendor/ort/package/dist/ort-wasm-simd-threaded.mjs",
                          WEB / "vendor/ort/package/dist/ort-wasm-simd-threaded.wasm",
                          WEB / "vendor/three/package/build/three.module.js",
                          WEB / "vendor/three/package/build/three.core.js"]
            ],
        },
        "benchmark_panel_frozen": {
            "order": panel,
            "case_ids": panel,
            "scenario": "B_learned",
            "inplace_turn_wz_radps": 0.675,
            "turn_segment_ids": ["turn_cw", "turn_ccw"],
            "unpaced": {"browser": "Chrome 157", "rendering": False, "paced": False, "all_three": True},
            "paced": {"rendering": True, "foreground_required": True, "canvas_target": [1280, 720],
                      "all_three_attempted": True, "at_least_left_origin_success_attempt": True},
            "native_reference_baseline": {
                "back_171003": {"success": False, "end_reason": "keep_pose_timeout_not_ready:13_pose_sit_final", "sim_duration_s": 72.36},
                "side_right_171022": {"success": False, "end_reason": "recovery_timeout_not_stable_guard", "sim_duration_s": 40.00},
                "side_left_171011": {"success": True, "end_reason": "END", "sim_duration_s": 74.08},
                "native_unpaced_benchmark": {"rtf": 7.16, "actor_p50_ms": 1.719, "tick_p50_ms": 2.765, "tick_p95_ms": 2.940, "tick_p99_ms": 3.301, "frac_over_20ms": 0.0, "rss_peak_mb": 448.7},
            },
            "stage_criteria": {
                "actor_normalized_output_max_abs_tolerance": 1e-5,
                "observation_target_parity_source_tolerances": 1e-5,
                "physics_motor_contact": "model/static state/dc motor exact; contact APIs verified with mj_contactForce; normal/initial contact states match native fresh-forward; engine-version numerical differences disclosed separately",
                "scheduler": "all frozen transitions/timeouts/retries/fall debounce/arc criteria/commands verified against native fixtures",
                "unpaced_rtf_target": ">=1.0 required, >=1.5 preferred (engineering target, not read as license to change physics)",
                "paced_timing_target": "sim elapsed within +/-1% of active wall over completed >=30 s interval excluding startup/pauses, no dropped ticks",
                "deadline_target": ">=99% full computational ticks <=20 ms and no sustained growing backlog (report exact fraction/max if unmet)",
                "render_target": ">=30 FPS average preferred; report stalls/low percentiles; physics fixed even if render lags",
                "offline_requirement": "after all local assets loaded, no network request/RPC needed to run closed-loop episode",
                "behavior_requirement": "honest terminal statuses/segments; no behavioural fixes, tuning, or fallback controllers",
            },
        },
        "browser_environment": {
            "chrome_version": chrome_ver, "os": "Ubuntu 22.04.5 LTS", "display": "Xorg :1",
            "headless_uses_swiftshader": True, "foreground_gpu_to_be_recorded_in_runs": True,
            "node_npm": "absent", "python": "env_isaaclab Python 3.12 (offline export/qualification only)",
            "rtx_3090_forbidden": True, "training_or_accelerator_inference_gpu_hours": 0.0,
        },
        "frozen_known_fixture_failures_and_revisions": [
            {"issue": "initial contact_states fixture expected values were captured from settled solver warmstart; browser fresh-forward matched native fresh-forward; fixture regenerated with warmstart-neutral protocol (original expected retained).",
             "status": "resolved fixture protocol, native parity confirmed"},
            {"issue": "synthetic deep wall-penetration state expects 380831 N nonfoot force in native 3.12; WASM 4.2 fresh-forward differs by ~111k N (solver/collision version difference). All other static states match to FP32/force tolerance.",
             "status": "unresolved disclosed engine-version difference; no tuning; contact API verified"},
            {"issue": "cached DoubleBuffer GetView() views became detached after WASM memory growth; fixed to refresh GetView after each call.",
             "status": "resolved in development; before freeze"},
            {"issue": "KEEP_POSE golden obs reconstruction initially used post-step prev_channel instead of applied-target channel at tick_pre; fixed fixture/test to use applied target channel including reactivation ticks.",
             "status": "resolved before freeze"},
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path_out = OUT / "browser_manifest_frozen.json"
    path_web = WEB / "BROWSER_MANIFEST_FROZEN.json"
    text = json.dumps(manifest, indent=2) + "\n"
    path_out.write_text(text); path_web.write_text(text)
    h = sha(path_out)
    (OUT / "browser_manifest_frozen.sha256").write_text(f"{h}  browser_manifest_frozen.json\n")
    print("frozen manifest", h, "bytes", path_out.stat().st_size)
    print("actors hash ok", all(v["hash_ok"] for v in ck.values()))
    print("source hashes missing", [k for k, v in source_hashes.items() if not v["exists"]])

if __name__ == "__main__":
    main()
