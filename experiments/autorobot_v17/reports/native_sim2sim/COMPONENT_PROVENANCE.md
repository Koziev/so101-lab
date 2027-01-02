# COMPONENT_PROVENANCE — V17-SIM2SIM-C01

- Generated: 2027-01-02T06:41:03.400261+00:00
- Frozen manifest: `<WORKSPACE_ROOT>/autorobot_v17/configs/manifest_frozen_sim2sim.json` SHA-256 `a24383273c40b7454fb33b6f65792697c8b901e2a6ba30e2557945b3d674683f`
- Base protocol: `configs/protocol_frozen_r12.json` SHA-256 `865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518`
- Reference R1.5 manifest: `configs/manifest_frozen_r15.json` SHA-256 `85cd5aa3a2b49786ba49dabe79b1c2e79d09a71944b4ed2ece8958e22990f3d6`

## Six frozen actors (CPU float32, unchanged weights)

| Actor | Checkpoint | SHA-256 |
| --- | --- | --- |
| WALK_DPVC | `<WORKSPACE_ROOT>/autorobot_v14/output/exp002/seed134/checkpoints/model_800.pt` | `afc1b89cbec595b3b09c0b3c6540314b236bcf4bf1a68df5c832e50fcd925d3c` |
| KEEP_POSE | `<WORKSPACE_ROOT>/autorobot_v15/output/exp008/seed193/checkpoints/model_800.pt` | `86c41f8510401535613f77b98505ba12578b43fded9876d22ecf8e16f412f541` |
| RECOVER_BACK | `<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/back/selected_actor.pt` | `c1385fc64f712778cb06abd57806dfb0006db76fe6ff12232fd6a00e41df70fb` |
| RECOVER_LEFT | `<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/side_left/selected_actor.pt` | `f13ae553ecfa2d62bd0a57047bb5bce7af4ffca2117397817d0ab30e070e0a7d` |
| RECOVER_RIGHT | `<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/side_right/selected_actor.pt` | `c8e1f4270c4b14b8a22407dc1c5cb2797617ce4da6a4bd2db00b2e1077efaa65` |
| RECOVERY_STABILIZE | `<WORKSPACE_ROOT>/autorobot_v16/output/AFR_STABILIZE_R3/policy/learned/selected_actor.pt` | `25f2dbdfa421aae6c60ff1b2698c49d37b52c79d638d45f1b321873c46844e13` |

- KEEP_POSE uses exact C03-B exp008/seed193 model_800 via `v15skills_dppc_c03.adapter.DPPC03KeepPoseAdapter` (adapter source SHA `1c2480c25291bc95f4df616a922b79d8f8f9ec716ba00e694654f6e803d057d9`, action codec SHA `b1abd4490f55023895417b32b1e8b42a599f86bc790b9dce78263dd35f6d13b2`).
- MOVE_FEET DLC exp003 checkpoint recorded deferred-only; not loaded or executed.
- Scheduler: `autorobot_v17/r15/scheduler_r15.py` + `r12/scheduler_r12.py` procedural FSM reused verbatim read-only (hash in scheduler parity file); runtime state/physics/sensors replaced by `autorobot_v17/sim2sim/session.py`.
- Policy observations/action codecs: source v15skills/v15skills_dppc_c03/v16 recovery & stabilizer adapters read-only; verified actor parity in `actor_parity/`.

## Native model bundle

- Scene: `autorobot_v17/sim2sim/assets/go2_native/scene.xml` SHA `a14e3d2f3ecb99a9597c8842e519747fcf730c0569a77c2641dfff6e87fc48e8`
- Source USD extracted spec: `source_model_spec.json` SHA `54cfc1a439f556717801875a63cca3ee205b07157a3f639bf83a8a603007fd6f` (Isaac Lab cached `go2.usd` + instanceable mesh layer hashes recorded inside)
- Manifest: rigid masses/COM/principal inertias and 27 collision primitives extracted from source `go2.usd`; visual OBJ meshes from MuJoCo Menagerie unitree_go2 at pinned commit `75baad4273c9baa79bbafd158a96098831a96b3a` with BSD-3 license copy `LICENSE_MENAGERIE`.
- 19 robot bodies (base, 2 head, 4x(hip,thigh,calf,foot)), 12 named hinge joints canonical FL/FR/RL/RR x hip/thigh/calf, one free root, 30x30m floor + 0.5m fences; all relative paths.

## Hashes of source/prior data

- `walk_checkpoint`: `afc1b89cbec595b3b09c0b3c6540314b236bcf4bf1a68df5c832e50fcd925d3c` expected `afc1b89cbec595b3b09c0b3c6540314b236bcf4bf1a68df5c832e50fcd925d3c` ok=True
- `keep_pose_c03_checkpoint`: `86c41f8510401535613f77b98505ba12578b43fded9876d22ecf8e16f412f541` expected `86c41f8510401535613f77b98505ba12578b43fded9876d22ecf8e16f412f541` ok=True
- `recover_back_checkpoint`: `c1385fc64f712778cb06abd57806dfb0006db76fe6ff12232fd6a00e41df70fb` expected `c1385fc64f712778cb06abd57806dfb0006db76fe6ff12232fd6a00e41df70fb` ok=True
- `recover_left_checkpoint`: `f13ae553ecfa2d62bd0a57047bb5bce7af4ffca2117397817d0ab30e070e0a7d` expected `f13ae553ecfa2d62bd0a57047bb5bce7af4ffca2117397817d0ab30e070e0a7d` ok=True
- `recover_right_checkpoint`: `c8e1f4270c4b14b8a22407dc1c5cb2797617ce4da6a4bd2db00b2e1077efaa65` expected `c8e1f4270c4b14b8a22407dc1c5cb2797617ce4da6a4bd2db00b2e1077efaa65` ok=True
- `recovery_stabilize_checkpoint`: `25f2dbdfa421aae6c60ff1b2698c49d37b52c79d638d45f1b321873c46844e13` expected `25f2dbdfa421aae6c60ff1b2698c49d37b52c79d638d45f1b321873c46844e13` ok=True
- `move_feet_deferred_only`: `915d8ea7e25350c14ef9599c6c64edbd55c73b99db2cb07893706ac3d019937f` expected `915d8ea7e25350c14ef9599c6c64edbd55c73b99db2cb07893706ac3d019937f` ok=True
- `c03_adapter_source`: `1c2480c25291bc95f4df616a922b79d8f8f9ec716ba00e694654f6e803d057d9` expected `1c2480c25291bc95f4df616a922b79d8f8f9ec716ba00e694654f6e803d057d9` ok=True
- `c03_action_codec_source`: `b1abd4490f55023895417b32b1e8b42a599f86bc790b9dce78263dd35f6d13b2` expected `b1abd4490f55023895417b32b1e8b42a599f86bc790b9dce78263dd35f6d13b2` ok=True
- `c03_t4_reference`: `97015b07127aeecc4aa2fae6941ecc7bc205e905248649091be1496cdf41d722` expected `97015b07127aeecc4aa2fae6941ecc7bc205e905248649091be1496cdf41d722` ok=True
- `base_protocol_r12`: `865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518` expected `865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518` ok=True
- `r15_manifest`: `85cd5aa3a2b49786ba49dabe79b1c2e79d09a71944b4ed2ece8958e22990f3d6` expected `85cd5aa3a2b49786ba49dabe79b1c2e79d09a71944b4ed2ece8958e22990f3d6` ok=True
- `c03_fresh_fixture`: `b108af6a3d30b8d636b588dc07f1fa2672ae1c8ce2de8fe5da74e0d41968394b` expected `None` ok=None
- `v16_detector_r3`: `5de1788b21fcf1c4c449bb2d2f6d3881c6cb8cdf4269092aa6365217b9dadea3` expected `None` ok=None
- `v16_detector_config`: `40f347cc17d66a3e584cbf94806fd78ab332ef1f601e2efd0b34c71e2795702d` expected `None` ok=None
- `v15skills_adapters`: `c0f421b5ec0f8d2fe95d6520e39ba325aaa6a0afee86f594a1009412e4a4d35b` expected `None` ok=None
- `v15skills_obs`: `932f24f61f6c6055a1ad63e3cd34e64734d50a1986108021dd79a266e99aabb0` expected `None` ok=None
- `v15skills_geometry`: `85b1883e356b57f9d8753839ffa678c0b7ae72f1b1634bfd65d604ccb1414a9a` expected `None` ok=None
- `v15skills_constants`: `c56b5ff7ec4b9d3d37b54680c652aefea3b7893f6dbea3f520c147924c92f69f` expected `None` ok=None
