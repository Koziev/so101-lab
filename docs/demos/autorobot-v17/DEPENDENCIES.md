# Pinned browser dependencies (V17-WEB-C01)

No Node/npm toolchain was installed or required. Pinned npm registry tarballs were
downloaded into `web/vendor/` during Stage A and are served locally as static ESM /
WASM / JS assets. Runtime never contacts a CDN or registry.

| Package | Version | Local path | Source tarball | License | Role |
| --- | --- | --- | --- | --- | --- |
| `@mujoco/mujoco` | 4.2.0 | `vendor/mujoco/package/` | `https://registry.npmjs.org/@mujoco/mujoco/-/mujoco-4.2.0.tgz` (sha256 `70430a085cf0a5087f0df3e074e3a8cbbe158e456aeb983c2b811d8a2d950fb3`) | Apache-2.0 | MuJoCo WASM physics (`mj_step`, `mj_forward`, `mj_jac`, `mj_contactForce`, `mj_name2id`) |
| `onnxruntime-web` | 1.31.1 | `vendor/ort/package/` | `https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz` (sha256 `bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c`) | MIT | CPU/wasm inference for six frozen ONNX actors; `ort.wasm.min.js`, single-thread, no COOP/COEP needed |
| `three` | 0.188.0 | `vendor/three/package/` | `https://registry.npmjs.org/three/-/three-0.188.0.tgz` (sha256 in `lockfile.json`) | MIT | WebGL rendering only; separated from physics/control |

Exact resolved URLs, SRI integrity strings and local tarball hashes are recorded in
`lockfile.json` and `package-lock.json`. License texts are in `web/licenses/`:
MuJoCo Apache-2.0, ONNX Runtime MIT + third-party notices, Three.js MIT, and the
original Go2 Menagerie asset license/README (`LICENSE_MENAGERIE`).

Important version note: the host's native MuJoCo for V17-SIM2SIM-C01 is **3.12.0**;
the current maintained browser build of `@mujoco/mujoco` is **4.2.0**. No older
WASM build was substituted and no physics parameter was tuned to compensate.
Physics/contact checks vs native 3.12.0 are reported explicitly (normal/initial
contact states match; a synthetic deep wall-penetration fixture differs numerically
because of the engine version difference).
