# Deferred recovery/stabilization issue note (V17-WEB-C01)

No training, retuning, self-collision changes, safety bypasses, or behavioral fixes
were performed. Browser failures below are retained as measured evidence.

## Compiled collision filters and actual observed contact pairs

- Native and browser physics models use the original v17 collision masks:
  robot collision geoms `contype=1, conaffinity=0`; world floor/fence geoms
  `contype=0, conaffinity=1`. MuJoCo pair predicate
  `(contype1 & conaffinity2) || (contype2 & conaffinity1)` therefore yields:
  - robot–robot (limb–limb) contacts **impossible** (`false` in compiled WASM model audit),
  - robot–world contacts **possible** (`true`).
- Actual unique contact pairs observed during all three unpaced browser primary runs
  (17 pair types per run) were **only** `floor + col_*` robot links/feet. No wall and
  no robot–robot/limb–limb contacts occurred. Evidence:
  `audits/browser_compiled_model_and_deferred_contacts.json`.
- Therefore observed failures cannot be attributed to limb-on-limb blocking in this
  model; they are ground/body contact dynamics, near-limit poses, learned-goal
  compatibility, or contact-dynamics divergence (WASM MuJoCo 4.2.0 vs native 3.12.0).

## Browser primary terminal evidence

| Case | Browser terminal cause | Evidence (actual browser run) |
| --- | --- | --- |
| `back_171003` | `keep_pose_timeout_not_ready:13_pose_sit_final` (71.26 s, 3563 ticks) | Recovery/STABILIZE/P4 + all 10 WALK segments succeeded. Final SIT timeout: anchor drift 0.05883 m > 0.050 m tolerance; otherwise near target (h_front 0.32268 vs 0.3247, h_rear 0.09551 vs 0.0953, pitch_err −0.39°, roll −1.75°, speed 0.0115 m/s), 4 floor-foot contacts, R2 flag counts all zero. Native also fails final SIT timeout at 72.36 s. |
| `side_right_171022` | `recovery_timeout_not_stable_guard` (40.00 s, 2000 ticks) | RECOVER_RIGHT timed out without 101 consecutive stable observations; R2 flag counts all zero; no incidents/retries triggered. Terminal floor contacts: base 79.08 N, RL hip 6.96 N, Head_lower 61.30 N (3 contacts, all floor-robot). Native reaches same 40.00 s recovery timeout. |
| `side_left_171011` | `keep_pose_timeout_not_ready:13_pose_sit_final` (72.68 s, 3634 ticks) | Recovery/STABILIZE/P4 + all 10 WALK segments succeeded. Final SIT timeout: anchor drift 0.05081 m > 0.050 m by 0.81 mm; h_front 0.32137, h_rear 0.09590, pitch_err −0.68°, roll −1.28°, speed 0.0088 m/s, 4 floor-foot contacts, R2 flag counts all zero. Native side_left succeeded in 74.08 s (native final SIT reached in 8.08 s); this near-boundary difference is disclosed as engine/contact-dynamics divergence, not cured. |

Recovery/stabilize segments for back and side_left had zero R2 flag tick counts and
no incidents/retries; all six frozen actors were verified numerically before these
runs. Side_right's learned recovery reaches near-target quiet behavior only briefly
(detector max quiet run 4 ticks, far below the 101-observation window), matching
native failure.

## Suggested future analysis

- Compare MuJoCo 3.12 native and 4.2 WASM long contact trajectories for SIT anchor
  drift sensitivity near the 0.05 m boundary; consider matching WASM/native engine
  versions if a compatible maintained browser build becomes available.
- For side_right recovery, inspect contact/rollover divergence vs Isaac R1.5 source
  (native already fails); no retraining in this campaign.
- Retain contact-pair/force logging if adding richer failure diagnostics later.
