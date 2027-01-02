# AutoRobot v17 — curated experiment record (V17)

This directory is the public, curated reproduction record for **AutoRobot v17**
(2027-01-02). It contains the actual task specifications, final qualification
reports, compact benchmark/parity summaries, key Scheduler/adapter/native-sim2sim
source files and offline export scripts. The tested browser application is published
separately and README-served at [`docs/demos/autorobot-v17/`](../../docs/demos/autorobot-v17/).

## Qualifications (retained exactly; no retuning in publication)

| Primary panel (frozen) | Isaac Lab R1.5 | Native MuJoCo 3.12.0 | Browser WASM MuJoCo 4.2.0 |
| --- | --- | --- | --- |
| back_171003 | Success 66.22 s | FAIL final SIT timeout, 72.36 s | FAIL final SIT timeout, 71.26 s |
| side_right_171022 | Success 66.66 s | FAIL recovery timeout, 40.00 s | FAIL recovery timeout, 40.00 s |
| side_left_171011 | Success 67.82 s | Success 74.08 s | FAIL final SIT timeout, 72.68 s |
| Strict full-sequence successes | **3/3** | **1/3** | **0/3** |

The browser left-side final SIT miss is the specified 5 cm anchor-drift tolerance:
0.05081 m observed vs 0.05 m allowed (0.81 mm over); back-side drift was 0.05883 m.
All six exported actors passed native-reference parity ≤1.0e-5 (max normalized
output deviation 1.91e-6); unpaced browser RTF was 62.90–70.83×; foreground paced
runs on Intel UHD Graphics 630 hardware WebGL2 (Chrome 157) achieved ~60 FPS, 0%
computational ticks >20 ms and bounded sim/wall drift ≤0.0165%. The browser demo
requires WebGL2 with browser graphics acceleration enabled (in Chrome check
`chrome://gpu`). An LLM Planner is not implemented; future policy/Planner work is
deferred to the next experiment.

## Contents / index

- `tasks/` — frozen v17 task specifications: R1, R1.1–R1.5, native sim2sim and browser.
- `reports/isaac_r15/` — final Isaac Lab R1.5 report, provenance, commands, audit, state.
- `reports/native_sim2sim/` — V17-SIM2SIM-C01 final report, provenance, commands, audit, state, plus camera-fix report/manifest.
- `reports/browser_web/` — V17-WEB-C01 final report, provenance, commands, audit, deferred issues, state and frozen browser manifest (sanitized copy).
- `benchmarks/` — compact per-case benchmark/parity results (no huge raw trace dumps):
  `summary_comparison.csv`, `unpaced_summary.csv`, `unpaced_benchmark_compact.json`,
  `paced_summary.csv`, `primary_results_compact.json`, `primary_segment_results.csv`,
  `actor_parity_summary.json`, `contact_parity_summary.json`, `initial_state_parity.json`,
  `scheduler_logic.json`.
- `source/autorobot_v17/sim2sim/` — native MuJoCo session, actuator, runtime, parity and fixed camera code; original Go2 `scene.xml` + Menagerie license/README. Visual mesh OBJ files are already published under `docs/demos/autorobot-v17/assets/model/meshes/`; copy them alongside `scene.xml` for native runs.
- `source/autorobot_v17/` — frozen procedural Scheduler/adapter/metrics/constants in original package layout, with `r11/`, `r12/`, `r15/`, `sim2sim/` modules. External v13–v16 source trees and checkpoints remain outside this repository (needed to run some original Python modules stand-alone).
- `source/exporters/` — offline ONNX/model/fixture/visual-map/freeze exporters from `web/scripts/`.
- `provenance/` — detailed compiled model audit, export provenance and browser contact/self-collision evidence.
- `INDEX.json` — complete published file list, sizes, public-copy SHA-256 and redaction counts.

## Frozen actor checkpoints (not redistributed as `.pt`; ONNX versions are in demo)

| Actor | Frozen checkpoint identity | Checkpoint SHA-256 |
| --- | --- | --- |
| WALK_DPVC | v14 exp002 seed134 model_800.pt | `afc1b89cbec595b3b09c0b3c6540314b236bcf4bf1a68df5c832e50fcd925d3c` |
| KEEP_POSE | v15 DPPC-C03 B exp008 seed193 model_800.pt | `86c41f8510401535613f77b98505ba12578b43fded9876d22ecf8e16f412f541` |
| RECOVER_BACK | v16 AFR_R3_5/policy/back/selected_actor.pt | `c1385fc64f712778cb06abd57806dfb0006db76fe6ff12232fd6a00e41df70fb` |
| RECOVER_LEFT | v16 AFR_R3_5/policy/side_left/selected_actor.pt | `f13ae553ecfa2d62bd0a57047bb5bce7af4ffca2117397817d0ab30e070e0a7d` |
| RECOVER_RIGHT | v16 AFR_R3_5/policy/side_right/selected_actor.pt | `c8e1f4270c4b14b8a22407dc1c5cb2797617ce4da6a4bd2db00b2e1077efaa65` |
| RECOVERY_STABILIZE | v16 AFR_STABILIZE_R3/learned/selected_actor.pt | `25f2dbdfa421aae6c60ff1b2698c49d37b52c79d638d45f1b321873c46844e13` |

The six ONNX exports with unchanged weights are published in
`docs/demos/autorobot-v17/assets/models/` with hashes in its `manifest.json` and
`PUBLICATION_NOTES.md`. Original PyTorch training checkpoints and full training data
are **not** redistributed here; full training reproducibility is not claimed.

## Reproduction

Browser demo (static HTTP server only; no Python simulation backend):

```bash
# from repository root, serving the published site docs
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
# open http://127.0.0.1:8000/demos/autorobot-v17/index.html  (subpath-aware relative URLs)
# benchmark: http://127.0.0.1:8000/demos/autorobot-v17/benchmark.html
```

Frozen reports document exact original commands and offline CPU export steps; the
browser app at `docs/demos/autorobot-v17/` is a self-contained static bundle. For
native/Isaac reproduction, the original workspace source, frozen checkpoints,
external v13–v16 trees and configs must be restored in a compatible environment
(`<WORKSPACE_ROOT>` placeholders in published copies mark the original workstation
root; original unsanitized manifests/evidence remain in the author's local v17
output archive). No network CDN, WebSocket server, API key or remote inference is
required by the published browser demo.

## Licensing / provenance / sanitization

Original v17 code/reports/artifacts are covered by the repository's CC BY-NC 4.0
license (see repository README). Third-party dependencies and assets retain their
own licenses and are **not** relicensed: MuJoCo Apache-2.0, ONNX Runtime Web MIT
(+third-party notices), Three.js MIT, Unitree Go2 Menagerie assets BSD-3-Clause.
Full license texts are published in `docs/demos/autorobot-v17/licenses/` and
`docs/demos/autorobot-v17/PUBLICATION_NOTES.md`.

Publication copies under this directory replace workstation absolute path prefixes
(project-root and user-home prefixes) with `<WORKSPACE_ROOT>/` or `<HOME>/`; this
affects metadata/report strings only, never browser runtime logic,
model weights, physical parameters or original local artifacts. `INDEX.json`
records per-file public hashes and replacement counts. No `.pt` checkpoint binaries,
raw traces, caches, browser profiles, credentials or private logs are published.

The corrected native video is `docs/assets/autorobot_v17/native_side_left_full_sequence.mp4`
(actual 74.08 s strict-success side_left episode, 2223 frames/74.1 s, source camera-fix
manifest verified; re-encoded H.264/yuv420p/faststart 18,318,554 bytes from 43,537,450-byte
source; no shortening/reordering). Source original and camera-fix report remain in the
local v17 archive; hash details are in the final local publication report. The earlier
uploaded `back_recovery_full_sequence.recoded.mp4` on main is unrelated and preserved.
