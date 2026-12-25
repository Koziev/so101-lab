# AutoRobot — cumulative experimental knowledge
**Reusable reference v1.0; update with dated evidence after campaigns, preserve prior revisions.**

## Historical references

| Version | Evidence and lesson |
|---|---|
| v4 | Warm-started policies could inherit identical abnormal gait; standalone retraining of one candidate failed. Supervisor budgets/stall handling exposed observability issues. Measured from-scratch training and explicit heartbeat, budget and artifact tracking are required. |
| v5 / v5.1 | From-scratch PPO produced functional walking; single hind-limb sticking/twitching recurrent. Added energy penalty did not resolve it (other hind leg affected). Stronger efficiency penalties are not automatically healthier gait. |
| **v5.2 exp006** | Healthy natural-looking four-limb walking from random initialization (seed44, selected model_500, not the last model). Verified frozen reference passed 20/20 arena, 8/8 straight, 8/8 curved on v8 fresh holdout with zero falls. Later checkpoints had increased work and ultimately weaker legacy symmetry/diagnostic safety; later strict gait scores not yet known unless newly evaluated. |
| v6 (F1/F1.1/F2/F2-R/F3) | Fixed v5.2 exp006 policy pushed crates; closed-loop correction of crate drift and hierarchical navigation/manipulation worked in a baseline Continuous Sokoban scene (some crates parked). Near-object movement revealed lack of dependable STAY, low-speed/disengagement, strafe and in-place turn. Do not expect procedural high-level control to compensate for all low-level limitations. No claim all Sokoban maps solved. |
| v7 | Expanded commands and step transfers. Ordinary/low-speed planar motion, STAY/STRAFE and disengagement partly qualified, but persistent asymmetric/support-deficient gait, unreliable turning and failed step transfer. Second-round PPO and demonstration/BC+PPO did not establish a high-fidelity multi-skill policy. Advanced skills deferred until ordinary gait reliable. |
| v8 initial (exp001–003) | Original v5.2 exp006 recipe reproduced from scratch, global seeds45–47, T=24. None qualified strict gait at model_500; none at development model_1000/1500. 1500 extension was resume-approximate. Limb defect varied by seed (RR, FL/RL, RL). Function/velocity tracking alone insufficient. |
| v8 reward/rollout ablations (exp004–006) | Three seeds each; all nine strict gait 0 on every evaluated condition. Minimal tracking/dead-band reward collapsed (holdout arena falls 7/14/20); T16 often moved but unusual/asymmetric hind limbs; T48 overturned in two seeds (20/0/20 arena falls). Original 24-step, 19-term recipe remained best functional baseline at equal interactions. T48 equal-optimizer-update comparison not tested, so do not generalize. |
| **v8 curriculum (exp007–009)** | Fresh fixed800 control, fixed1200 slow, and adaptive start-heading-bound. 9 uninterrupted seeds (3 per arm), 1,201 updates each, 5.35 GPU-hours out of 6, 36 verified videos, 0/36 development candidate checkpoints fully gait-qualified. Adaptive stayed at 0.30 rad with zero promotions; this tests a stalled restricted-heading scheme, not all adaptive curricula. Slow schedule had better mean gait-window proxy (29.9% vs 13.9% fixed800 at end), but broader safety regression. |

## Valuable partial reference: v8 curriculum exp008/seed47

User visually assessed terminal videos in ~/polygon/autorobot_v8/curriculum/output/exp008/seed47/videos/ as very good, approximately as natural-looking as historical v5.2 exp006. Preserve and inspect both reference policies. Do not equate favorable videos with robust qualification.

| Saved checkpoint | New holdout strict arena | Straight | Curved | Arena falls |
|---|---:|---:|---:|---:|
| model_500 | 9/20 | 0/8 | 0/8 | 6/20 |
| model_1000 | 4/20 | 4/8 | 0/8 | 6/20 |
| model_1200 | 3/20 | 4/8 | 0/8 | 7/20 |

Terminal slow curriculum reached full heading bound only at the end (28,800 ticks; model_1200 after 28,824), so it did **not** test consolidation after prolonged full range. The adaptive promotion gate mostly failed straight support-window criteria and often fall safety; tracking often passed. Do not assume narrower headings alone solve gait or that the slow schedule is already a robust improvement.

## Mechanistic working hypotheses, not established causes

- Binary foot contact can be earned by toe touching without meaningful load, allowing asymmetric propulsion. Existing participation term uses 1 N contact, not measured body-weight support. Tight tracking reward alone was demonstrably insufficient.
- Left/right imbalance, clearance/dragging, missing-load duration and mirrored curved asymmetry recur; the abnormal limb changes by seed. Check joint mappings/default poses, actuator and sensor calibration, mirror transforms and command exposure before blaming a specific servo or assuming a universal gait failure.
- Original oracle commands mostly forward, cumulative coverage/navigation is coupled to locomotion; v8 headings only changed initial reset distribution. Independently sampled symmetric velocity commands could disentangle navigation from locomotion in a future controlled study.
- A global seed affects initialization, environment randomization, action sampling and minibatch order; GPU physics is not bitwise deterministic. Existing scores cannot isolate which RNG source creates good/bad trajectories. Historical per-step training data were not retained, so reconstructing actual distributions retroactively is impossible; newer monitor summaries enable limited temporal analysis.

## Read-only evidence paths

Actual local path may differ (e.g. v5.2 directory uses a dot). Resolve from the user's workspace without editing earlier versions.

- ~/polygon/autorobot_v5.2/output/exp006/ selected checkpoint and validation history; v8 reference copy and hash in [BASELINE_RECIPE.md](BASELINE_RECIPE.md).
- ~/polygon/autorobot_v6/output/F1*/ , F2*/ , F3*/ , reports and skill provenance.
- ~/polygon/autorobot_v7/ and round2/ training reports, diagnosis, research sources, evaluator/calibration and demonstration-PPO reports.
- ~/polygon/autorobot_v8/ reproduction audit and final report, ablations/FINAL_REPORT.md and curriculum/FINAL_REPORT.md, CURRICULUM_AUDIT.md, RESEARCH_SOURCES.md, comparison tables, failure anatomy, per-seed checkpoints/evaluation/monitor traces.
- Blog background: [v5.2 locomotion training](https://koziev.github.io/so101-lab/blog/2026/12/22/autorobot-v52-an-autonomous-research-agent-trains-a-quadruped-locomotion-policy-from-scratch/) and so101-lab v6 report. Primary local artifacts remain authoritative.

Use known positive and defective references to calibrate diagnostics, not as pretraining or PPO data. Preserve negative results and avoid repeating unproductive modifications without a distinct hypothesis.
