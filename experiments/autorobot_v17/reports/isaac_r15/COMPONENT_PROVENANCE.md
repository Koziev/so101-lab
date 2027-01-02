# COMPONENT PROVENANCE — V17-SWITCH-R01_5

Campaign: **V17-SWITCH-R01_5**

## Frozen inputs verified by SHA-256

| Component | Path | SHA-256 |
| --- | --- | --- |
| C03 Arm B checkpoint | `<WORKSPACE_ROOT>/autorobot_v15/output/exp008/seed193/checkpoints/model_800.pt` | `86c41f8510401535613f77b98505ba12578b43fded9876d22ecf8e16f412f541` |
| C03 source adapter | `<WORKSPACE_ROOT>/autorobot_v15/src/v15skills_dppc_c03/adapter.py` | `1c2480c25291bc95f4df616a922b79d8f8f9ec716ba00e694654f6e803d057d9` |
| C03 action codec | `<WORKSPACE_ROOT>/autorobot_v15/src/v15skills_dppc_c03/action_codec.py` | `b1abd4490f55023895417b32b1e8b42a599f86bc790b9dce78263dd35f6d13b2` |
| C03 T4 read-only reference | `<WORKSPACE_ROOT>/autorobot_v15/scripts/v15_dppc_c03/t4_integration_c03.py` | `97015b07127aeecc4aa2fae6941ecc7bc205e905248649091be1496cdf41d722` |
| Base frozen R1.2 protocol | `<WORKSPACE_ROOT>/autorobot_v17/configs/protocol_frozen_r12.json` | `865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518` |
| WALK DPVC checkpoint | `<WORKSPACE_ROOT>/autorobot_v14/output/exp002/seed134/checkpoints/model_800.pt` | `afc1b89cbec595b3b09c0b3c6540314b236bcf4bf1a68df5c832e50fcd925d3c` |
| Recovery back actor | `<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/back/selected_actor.pt` | `c1385fc64f712778cb06abd57806dfb0006db76fe6ff12232fd6a00e41df70fb` |
| Recovery left actor | `<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/side_left/selected_actor.pt` | `f13ae553ecfa2d62bd0a57047bb5bce7af4ffca2117397817d0ab30e070e0a7d` |
| Recovery right actor | `<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/side_right/selected_actor.pt` | `c8e1f4270c4b14b8a22407dc1c5cb2797617ce4da6a4bd2db00b2e1077efaa65` |
| Learned stabilizer R3 | `<WORKSPACE_ROOT>/autorobot_v16/output/AFR_STABILIZE_R3/policy/learned/selected_actor.pt` | `25f2dbdfa421aae6c60ff1b2698c49d37b52c79d638d45f1b321873c46844e13` |

## Campaign-local changes (campaign-only; active default registry NOT modified)

- New additive package `autorobot_v17/r15/` and CLI `autorobot_v17/run_r15.py`.
- New config `configs/round1_5.json`, frozen manifest `configs/manifest_frozen_r15.json` (+sha256).
- Sole KEEP_POSE override: exact source `DPPC03KeepPoseAdapter` (Arm B exp008/seed193 model_800) with exact source action codec/limiter; wrapper only exposes v17 interface and logs observation-only telemetry.
- Sole protocol behavior override: `EpisodeRunnerR15._seg_target_twist` sets pure in-place turn rate for `turn_cw`/`turn_ccw` only (main 0.675 rad/s, control 0.45 rad/s); all gates/tolerances/timeouts/order/camera/physics unchanged.
- Observation-only telemetry: keep adapter q_request/q_applied/obs log, WALK 49-D obs/action log, session-step extra telemetry, continuity checks; none modifies control.

## Read-only prior sources

- v15 C03 source/adapter/action_codec/checkpoint, v15 C03 frozen manifest/T4 results.
- v16 R3.5 side_right policy card/config and recovery/stabilizer actors.
- v14 WALK DPVC source/checkpoint, v17 R1.2/R1.3/R1.4 reports, protocols, runners and outputs.
- All experiment artifacts under `output/V17_SWITCH_R01_5/` plus additive campaign files; earlier v17 outputs untouched (verified by snapshot). Disclosed external runtime temp staging under `v16/.tmp` was cleaned and r15 now forces all temp/cache paths inside v17 (see `audits/external_temp_cleanup.json`).
