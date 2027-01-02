# Component provenance — V17-WEB-C01

All prior v17 sources, configs, outputs and policy checkpoints were read-only and
preserved (1140 pre-existing files verified unchanged; see
`audits/preservation_before_after.json`). No retraining, fine-tuning, weight change,
policy promotion, or self-collision change was performed.

## Frozen reference hashes (verified at freeze and final audit)

| Component | Path | SHA-256 / identity |
| --- | --- | --- |
| Task | `AUTOROBOT_V17_BROWSER_TASK.md` | hash in `browser_manifest_frozen.json` | 
| Native sim2sim manifest | `configs/manifest_frozen_sim2sim.json` | `a24383273c40b7454fb33b6f65792697c8b901e2a6ba30e2557945b3d674683f` |
| R1.5 manifest | `configs/manifest_frozen_r15.json` | `85cd5aa3a2b49786ba49dabe79b1c2e79d09a71944b4ed2ece8958e22990f3d6` |
| R1.2 protocol | `configs/protocol_frozen_r12.json` | `865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518` |
| Native source scene | `autorobot_v17/sim2sim/assets/go2_native/scene.xml` | exact copy under `web/assets/model/scene.xml`; hash in `export_provenance.json` |
| WALK_DPVC checkpoint | v14 exp002/seed134/model_800.pt | `afc1b89cbec595b3b09c0b3c6540314b236bcf4bf1a68df5c832e50fcd925d3c` |
| KEEP_POSE checkpoint | v15 exp008/seed193/model_800.pt | `86c41f8510401535613f77b98505ba12578b43fded9876d22ecf8e16f412f541` |
| RECOVER_BACK checkpoint | v16 AFR_R3_5/policy/back | `c1385fc64f712778cb06abd57806dfb0006db76fe6ff12232fd6a00e41df70fb` |
| RECOVER_LEFT checkpoint | v16 AFR_R3_5/policy/side_left | `f13ae553ecfa2d62bd0a57047bb5bce7af4ffca2117397817d0ab30e070e0a7d` |
| RECOVER_RIGHT checkpoint | v16 AFR_R3_5/policy/side_right | `c8e1f4270c4b14b8a22407dc1c5cb2797617ce4da6a4bd2db00b2e1077efaa65` |
| RECOVERY_STABILIZE checkpoint | v16 AFR_STABILIZE_R3/learned | `25f2dbdfa421aae6c60ff1b2698c49d37b52c79d638d45f1b321873c46844e13` |

Exact source files (sim2sim session/actuator/runtime/parity/video, adapters,
schedulers R11/R12/R15, metrics/constants, v15 skills adapter/obs/geometry/action
codec, v16 detector/config/target/success spec) and their SHA-256 are listed in
`browser_manifest_frozen.json.source_hashes` and `audits/export_provenance.json`.

## Exported browser actors

Architecture: deterministic MLP (ELU hidden layers; linear output for WALK/KEEP,
tanh output for recovery/stabilize); no sampling, no normalizer, weights unchanged.
OPsets 17, input `[1, obs_dim]` name `obs`, output `[1, 12]` name `action`.

| ONNX actor | Obs dim | Hidden | Activation | ONNX SHA-256 | Native-ref parity max abs |
| --- | ---: | --- | --- | --- | ---: |
| `WALK_DPVC.onnx` | 49 | 512-256-128 | ELU linear | `e747c661578c3c40fa0e87c0177a55f0ac827ce211cf7446592918e3a5055eb6` | 9.54e-7 |
| `KEEP_POSE.onnx` | 62 | 512-256-128 | ELU linear | `6e00ae2ec8c181d17356b5f892be3845a968dd5aa9e7015552809e930e3dd565` | 4.77e-7 |
| `RECOVER_BACK.onnx` | 135 | 256-256-128 | ELU + tanh | `7d00eb438129742e6e16fb224bfb2938aef0a44dd0e4cd1b10dc9b14fb8389a2` | 1.19e-7 |
| `RECOVER_LEFT.onnx` | 135 | 256-256-128 | ELU + tanh | hash in `web/assets/models/manifest.json` | 1.79e-7 |
| `RECOVER_RIGHT.onnx` | 135 | 256-256-128 | ELU + tanh | hash in `web/assets/models/manifest.json` | 1.49e-7 |
| `RECOVERY_STABILIZE.onnx` | 137 | 256-256-128 | ELU + tanh | hash in `web/assets/models/manifest.json` | 8.94e-8 |

Hashes for all ONNX files are recorded in `web/assets/models/manifest.json` and the
frozen manifest. Browser ONNX Runtime Web golden results matched native PyTorch
within `parity/actor_parity_summary.json` (all ≤1e-5; max raw diff 1.91e-6 for
KEEP_POSE, others ≤7.2e-7; observations ≤3.84e-7, frame45 ≤1.2e-7, stabilize
displacement ≤6.0e-8).

## Browser dependencies and assets

| Dependency | Version | License | Local path | Notes |
| --- | --- | --- | --- | --- |
| `@mujoco/mujoco` | 4.2.0 | Apache-2.0 | `web/vendor/mujoco/package/` | official npm tarball sha256 `70430a...`; WASM physics |
| `onnxruntime-web` | 1.31.1 | MIT (+third-party notices) | `web/vendor/ort/package/` | official npm tarball sha256 `bdccdb...`; `ort.wasm.min.js` + single-thread `ort-wasm-simd-threaded.mjs/.wasm` |
| `three` | 0.188.0 | MIT | `web/vendor/three/package/` | official npm tarball `three-0.188.0.tgz`; `three.module.js` + `three.core.js` |
| Go2 assets | source scene.xml, 16 OBJ meshes | Menagerie license | `web/assets/model/` | exact source meshes + license/README; visual-only geoms removed from physics MJCF |

Licenses included under `web/licenses/` and copied to `web/dist/licenses/`.
Static bundle `web/dist/` has 74 files, 56,738,159 bytes; main app fetches 44
resources totaling ~55.88 MB (16 OBJ meshes ~28 MB, MuJoCo/ORT/Three runtime, six
ONNX models, configs). No CDN/runtime downloads.

## Browser source modules (all new, no native source modified)

`web/index.html`, `web/benchmark.html`, `web/styles.css`, `web/src/{constants,math,physics,actors,scheduler_helpers,arc,scheduler,renderer,main,benchmark}.js`,
offline exporters `web/scripts/{export_assets,export_visual_map,export_scheduler_fixtures,freeze_manifest,build_dist,run_paced_panel,cdp_client}.py`,
tests `web/tests/{test_core,test_scheduler_logic,test_sched,diag_contacts}.html` (+ development probes).
Hashes of all runtime files are frozen in `browser_manifest_frozen.json` and
`web/dist/bundle_manifest.json`.

## Dataset/fixtures

`web/assets/fixtures/*.json` generated from frozen native references only (archived
R1.5 traces/protocol and native model): actor golden observations/actions/targets,
frame45/displacement parity, physics/motor/contact/initial states, scheduler logic
and native scheduler parity snapshot. No native full-episode trajectory is used as
browser control input; browser runs simulate live from the initial case state.
