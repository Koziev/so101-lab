# REPRODUCIBILITY_AUDIT — V17-WEB-C01

## Frozen reference and manifest

- Authoritative task copied unchanged to `output/V17-WEB-C01/TASK.md` (sha256 `e39baa1a6f08c776a216de3dfed975f1624501411ac59a81eb9d962fc9165f47`).
- Browser manifest frozen **before formal measured runs** at 2027-01-02T08:51:34Z:
  `output/V17-WEB-C01/browser_manifest_frozen.json` sha256
  `52e0fd7d2f7707f18b2b782327d184fc214368a61d2972de04d7e261be118815`; copy `web/BROWSER_MANIFEST_FROZEN.json`.
- Manifest records original source hashes, six checkpoint hashes, ONNX actor manifest/hashes, initial case definitions, dependencies/tarballs/licenses, runtime file hashes, benchmark panel/stage criteria, browser/GPU environment and pre-freeze known fixture differences.
- All runtime fetch/import URLs in `web/index.html`, `web/benchmark.html`, `web/src/` and `web/dist/` are relative (subpath-tested); frozen protocol/target JSON and `assets/models/manifest.json` retain resolved source/checkpoint path strings only as provenance data, never as fetch URLs.
- `audits/frozen_integrity_audit.json`: all source hashes match; all six checkpoint hashes match; all frozen runtime file hashes match; 74/74 `web/dist` files match `web` sources and bundle manifest.
- Post-freeze edits were **automation-only** to `web/scripts/run_paced_panel.py` (screenshot time threshold and relative output path). Before/after copies preserved under `web/revisions/run_paced_panel_v0.py`, `v1.py`; logged in `audits/revisions.json`. Runtime browser source/assets/config/vendor/index/panel unchanged after freeze.

## Preservation audit (prior work untouched)

- Baseline captured before browser work: `.cache/sim2sim/web_baseline.json` (1140 pre-existing v17 files).
- Final check `audits/preservation_before_after.json`: **1140/1140 checked, 0 changed, 0 missing**.
- Original native simulation/camera-fix outputs and all prior campaign artifacts/configs unchanged; no policy weights or default registry modified; no writes outside working directory (temporary `/tmp/opencode` symlink for subpath test removed; project profile under `web/.chrome-profile`).
- No node/npm install, no apt/sudo/global npm, no driver/GPU/system/browser global setting changes, no GitHub publication, no secrets.

## Test/revision history (including initial failures and fixes)

1. **KEEP_POSE golden observation mismatch (0.4267)** on initial test: test passed post-step `prev_channel` as observation input; native observation uses previous applied-target channel at `tick_pre` (and actual physical target at reactivation). Fixed fixture/test (`prev_target_for_obs`/`prev_channel_for_obs`); reran, max obs diff 3.84e-7, pass.
2. **Contact fixture initial mismatch** on standing/fallen states because fixture expected values came from settled session warmstart while test reparsed qpos/qvel fresh; verified native fresh-forward equals browser fresh-forward to 0.0 on normal states; regenerated warmstart-neutral fixture expectations (original retained under `expected_original_session_state`). Deep wall-penetration fixture still differs due MuJoCo 4.2.0 WASM vs 3.12.0 native; disclosed, no tuning.
3. **Closed-loop side_right ended at 31.56 s with nonfinite flag** on first run: root cause cached `DoubleBuffer.GetView()` views becoming detached after WASM memory growth, yielding NaN in Jacobian/contact velocities. Fixed `web/src/physics.js` to refresh `GetView()` after each FFI call; reran, side_right matches native 40.00 s recovery timeout.
4. **Visual map v1 hardcoded body offsets** corrected by parsing original scene.xml into v2 before freeze (all 33 visual geoms, local transforms/materials/fovy).
5. **Paced automation script** fixes (screenshot trigger 10 s not 19 s; relative out-dir path) preserved as revisions above; runtime unchanged.

## Golden parity test results (final)

- Actors/observations: see `parity/actor_parity_summary.json`; all six pass ≤1e-5 tolerance (max normalized output diff 1.91e-6; obs 3.84e-7; frame45 1.19e-7; stabilize displacement 6.03e-8).
- Motor: 9 cases max diff 0.0. Initial states: all 3 pass (`parity/initial_states.json`), qpos ≤7.5e-9. Normal contact states pass with 0.0 diffs; deep wall penetration disclosed fail (`parity/contact_summary.json`).
- Scheduler logic: all pass (`parity/scheduler_logic.json`): 10 walk commands exact, 7 classifier, 8 fall sequences, 4 wait, 8 retry, 8 wrap, 8 timed-arc, frozen protocol invariants.
- Model audit: `audits/model_audit_detailed.json`, `audits/browser_compiled_model_and_deferred_contacts.json`: compiled native/WASM dimensions/names/masses/limits/masks/solver match; robot–robot collision impossible, robot–world possible; observed browser contacts only floor+robot links.

## Measured run reproducibility

- Commands/env in `RUN_COMMANDS.md`; Chrome 157, Ubuntu 22.04.5, Intel i7-9700K, Intel UHD Graphics 630 (foreground WebGL2), 60 Hz display, MuJoCo 4.2.0 WASM, ONNX Runtime Web 1.31.1 single-thread WASM, Three.js 0.188.0.
- Unpaced no-render benchmark (headless Chrome 157) and foreground paced runs share identical scheduler/actor code and produced identical primary outcomes (back 71.26 s SIT timeout, side_right 40.00 s recovery timeout, side_left 72.68 s SIT timeout); timings/statistics saved in `benchmarks/` and `primary/`.
- Offline closed-loop run: CDP network offline after all assets loaded; 0 requests, resource count 44→44, `navigator.onLine=false`, same side_right outcome (40.00 s). UI DOM test pass (`evidence/ui_controls.json`).
- Initial/post-run preservation and process checks: see `audits/` and `FINAL_REPORT.md` STOP section. No active campaign server/Chrome/test processes at stop; RTX 3090 unused; GPU training/inference = 0 h.

## Artifact hashes (sha256)

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `browser_manifest_frozen.json` | 41750 | `52e0fd7d2f7707f18b2b782327d184fc214368a61d2972de04d7e261be118815` |
| `state.json` | 6524 | `1bba0e1a5bc3aa767a5849ebd06add433a0a83532a3aca2855d59d9d2b8b03ba` |
| `TASK.md` | 27311 | `e39baa1a6f08c776a216de3dfed975f1624501411ac59a81eb9d962fc9165f47` |
| `benchmarks/unpaced_browser.json` | 1675616 | `3072565b2dbe5ca6c1173f495619f0af3b27b83ce6160a1a4b371c5994031115` |
| `benchmarks/unpaced_summary.csv` | 760 | `dd1bb63c96d9c41c352d3c5fe123361fb8e361ccc0b24458d14d2ff35f1e3866` |
| `benchmarks/summary_comparison.csv` | 2375 | `a63407c5baaf15e0cb26eb0ea662dcb7f076da5fc7b268793119e62ec3403142` |
| `primary/paced_online_back_171003.json` | 223398 | `aca270efab60171904ccd95944377d991a0bb1dcbbecf52e483af6a9a71f3c23` |
| `primary/paced_online_side_right_171022.json` | 87173 | `ca3ea6c994ec8e259aebff7957f426805dbb37cb7594c7aed22ec4bb7d1ca204` |
| `primary/paced_online_side_left_171011.json` | 223465 | `6889876afcdebf3b2afc3a80307e0f6c49b257a26db7f5359042afaf8366fe6a` |
| `primary/paced_offline_offline_side_right_171022.json` | 88501 | `40829fe63e4781dfc1af29b1d9600cffe7fd6e0237f146e2bd2d2f7d33218464` |
| `primary/paced_summary.csv` | 1761 | `62682686e84ce07e67c759e03f02cb56fe173c4c3a210ae85cc8e8ac2c39ef1b` |
| `parity/actor_parity_summary.json` | 1253 | `70f65441b69e45e20e3e18b17b97888b7f17eea671b074a95c5672d350e21d94` |
| `parity/initial_states.json` | 2054 | `52d476a3b9272bc02abf13b8f476c3dd21e6fa884545c5c93c6021e845d2269d` |
| `parity/contact_summary.json` | 2087 | `a9c958958dff207cf12ed2aae0c26731e785d774b3c6bed1e23e817ff39c1e67` |
| `parity/scheduler_logic.json` | 10061 | `16b0304e5316053aac94415d525e5317e0b01f0c00d25015f260d6b126f373e0` |
| `audits/model_audit_detailed.json` | 21296 | `3f1e188bf20ef8e85bc086039779c6d07caa465588edc9f0bcafde171ec5904a` |
| `audits/browser_compiled_model_and_deferred_contacts.json` | 37706 | `2d8406ef67442b946c33be9e40c1b43f8e45eb436db9aa31de8229cca1dc8842` |
| `audits/preservation_before_after.json` | 617 | `e637226ec533d2936ef035595724e791be6940778cd84a36ad58482aebdadadd` |
| `audits/frozen_integrity_audit.json` | 982 | `5972388657b397d07d44859d385f60968c0cb61505cd0db2fcf7e793ab58b90f` |
| `audits/environment_audit.json` | 2541 | `f67510e9ab5dbd153bc567506cec0e372f6259a295f77b09921002186827f6ea` |
| `network/online_load_network.json` | 15112 | `baf1b4c19e630ff9c27e8782a3bad79bdda6619d8007ecf312345d238412540e` |
| `network/offline_evidence.json` | 847 | `b839628c604381391679e33979447ec0ca5fd5ef4939e1e9a8079d6deb7e93dc` |
| `evidence/ui_controls.json` | 3352 | `9ebf2676ef4937b052f5d3c9da69921a3bd9c3ae08729ed9056d5e9743d63925` |
