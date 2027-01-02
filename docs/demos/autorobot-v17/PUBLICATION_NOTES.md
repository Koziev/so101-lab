# Publication copy notes — AutoRobot v17 browser demo

This directory is the static browser demo published from the V17-WEB-C01 frozen
bundle (`web/dist/`; original bundle manifest sha256
`9bd3a56e11e19d760515b700f0f321255095f6dd57e06356c1fe2a5ab6a268be`). The original manifest lists 74 bundle files (56,738,159 bytes, excluding the manifest
file itself); on disk the frozen directory has those 74 plus `bundle_manifest.json`.
This publication copy adds `PUBLICATION_NOTES.md` and `DEPENDENCIES.md` as
publication extras. It runs entirely client-side at
`/so101-lab/demos/autorobot-v17/index.html`; use Chrome/WebGL2 with graphics
acceleration enabled. No runtime server, CDN, network RPC or GPU inference is used.

## Publication-copy sanitization (only provenance fields)

Three JSON files contained workstation absolute path prefixes in metadata/provenance
strings that are not used as runtime URLs. In this publication copy only, the
original workstation project-root prefix (an absolute `/media/<user>/...` path) was
replaced with `<WORKSPACE_ROOT>/`:

| File | Original sha256 | Public-copy sha256 | Path prefix replacements |
| --- | --- | --- | --- |
| `assets/config/protocol_frozen_r12.json` | `865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518` | `563e4bf255ff090cac8956dce563fee8477ad2c965226cbb0079f7fc6650c05d` | 6 |
| `assets/config/target_pose_r3.json` | `55ee4d1cb88648cd697743a9ae91faa271769174319f092d8e71ee1b87a5b886` | `206b96aa5b81bed3c983272b2d228fd21c4cdb002ced1c9f88f68835448c26ba` | 1 |
| `assets/models/manifest.json` | `a6fd67070c8586951b09191649ccbd7d590ea053b697bf4746b6f6e695b47ffa` | `fe86fc73e623d1362c31df8ec4818f9300eb9859d56872b7cd105c8536100cf0` | 12 |

All other bundle files (including every ONNX actor, MuJoCo WASM, ONNX Runtime Web,
Three.js, JS control source, physics MJCF, visual meshes, fixtures, licenses,
package lockfiles and tests) are byte-identical to the frozen `web/dist` files; their
hashes are in `bundle_manifest.json` (public copy manifest sha256
`3a10770c0e79dc2e57a2b07541e5cd38a469ff9e45024c293c6a01be3dd89491`). No control logic, policy weights, physics parameters, initial
states or acceptance criteria were changed. Original bundle manifest sha256
`9bd3a56e11e19d760515b700f0f321255095f6dd57e06356c1fe2a5ab6a268be`.

Upstream third-party binaries contain standard upstream build/runtime strings
(e.g. MuJoCo `/home/runner/work/mujoco/...` debug paths and ONNX Runtime
`/home/web_user` sandbox home); these are unmodified official package contents, not
workstation/user data. See `licenses/` and `DEPENDENCIES.md` (licenses copied from the frozen `web/`
provenance tree); third-party terms are distinct from the repository's CC BY-NC 4.0
license for original project artifacts.

## Primary qualification (retained exactly)

Browser strict full-sequence success 0/3: back `keep_pose_timeout_not_ready:13_pose_sit_final`
(71.26 s), side_right `recovery_timeout_not_stable_guard` (40.00 s), side_left
`keep_pose_timeout_not_ready:13_pose_sit_final` (72.68 s; final SIT anchor drift
0.05081 m vs 0.05 m, 0.81 mm over). Isaac R1.5 3/3 strict; native MuJoCo 1/3 strict.
Unpaced browser RTF 62.90–70.83×; foreground paced rendered runs ~60 FPS with
0% computational ticks >20 ms and bounded sim/wall drift ≤0.0165%. Full evidence is
curated in the repository `experiments/autorobot_v17/` and original local reports
remain in `output/V17-WEB-C01/`.
