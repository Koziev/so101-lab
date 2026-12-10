---
date: 2026-12-07
categories:
  - Project
  - Lab notes
tags:
  - Unitree H2
  - PyBullet
  - OpenCode
  - DeepSeek
  - agentic robotics
  - humanoid
  - procedural control
  - negative result
---

# Autonomous Harness Control 3: An LLM Teaches Unitree H2 to Stand—but Not Yet to Walk

## From a walking quadruped to a balancing humanoid

In the [previous autonomous-harness experiment](https://koziev.github.io/so101-lab/blog/2026/12/06/autogo2-agent-generated-procedural-locomotion/), an LLM working through OpenCode developed a procedural crawling gait for a simulated Unitree Go2. The quadruped advanced 4.472 m in 30 seconds in three deterministic validation runs. This suggested a harder question: could the same software-agent approach develop locomotion for a **humanoid**, without a pretrained locomotion policy or reinforcement learning?

The first H2 walking attempt was negative: the biped took roughly one half-step, tipped and fell. Rather than immediately increasing the robot's simulated actuator strength or switching to RL, I began **`autoh2_v2`**, a staged follow-up designed to distinguish three possibilities: an incorrect simulation or evaluator, a controller that cannot yet balance, and a genuinely infeasible mechanical task.

The central hypothesis was:

> A general-purpose LLM, operating as a coding agent, can develop and validate progressively more demanding procedural balance and locomotion controllers for a simulated Unitree H2, while a frozen evaluator prevents the agent from making the benchmark easier.

**The result was a partial success.** The agent created a verified, reproducible controller for **30 seconds of unsupported standing**. It passed three fresh validation trials without falling, exceeding actuator limits or contacting the ground with non-foot links. It then failed to achieve the next milestone: controlled, sustained **85/15 lateral weight transfer with both feet continuously in contact**. A separate static-equilibrium optimization found candidate configurations satisfying that load split, but the tested dynamic controllers could not stabilize it.

This is a software-agent experiment. The LLM wrote, tested, revised and diagnosed control code; **it did not generate joint commands at each physics step**. No real H2 hardware was used.

## Experimental setup

| Component | Configuration |
|---|---|
| Robot | Unitree H2 humanoid, 31 actuated revolute joints, including 12 leg joints |
| Model source | [Official Unitree H2 description](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/h2_description) |
| Physics | PyBullet DIRECT, fixed 240 Hz step, flat ground |
| Coding-agent harness | OpenCode |
| Agent LLM | DeepSeek V4.1 Flash 1017 (`deepseek-flash`) |
| Controller | Procedural Python; position and bounded torque-control experiments |
| Specialized policy training | None; no RL or VLA fine-tuning |
| Measured evaluation | 30 s per trial, following a 2 s settle period |
| Final status | M1 passed; M2 blocked |
| Total orchestrator LLM token consumption (M0 + M1 + M2) | **424,638,321 tokens** |
| Monetary API cost | Not reported |

The experimental workspace and code are published in [`experiments/autoh2_v2`](https://github.com/Koziev/so101-lab/tree/main/experiments/autoh2_v2). The work uses the official [Unitree H2 URDF and meshes](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/h2_description), without modifying the physical model for nominal evaluation.

The model audit identified **37 links, 36 joints and 31 actuated revolute joints**. PyBullet loaded a total mass of **78.587 kg**, versus **75.587 kg** of explicit URDF inertial masses: three fixed sensor links without inertial definitions received an implicit kilogram each. This discrepancy was documented, not repaired. The foot-contact geometry comes from the ankle-pitch-link meshes. The H2 URDF assigns a comparatively low **19 N·m** effort limit to each ankle-roll joint, making lateral balance particularly demanding. These are simulation-model observations, not independently verified hardware specifications. See the [model audit](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/artifacts/model_audit_report.md).

The initial walking failure was preserved as an independent negative baseline. The new experiment did not overwrite the old code or results.

## Why a staged protocol mattered

Attempting a 30-second humanoid walk in one shot gave a visually clear failure but little information about its cause. In `autoh2_v2`, the task was decomposed into milestones with explicit acceptance criteria:

| Stage | Objective | Final outcome |
|---|---|---|
| M0 | Audit the model and create a trusted evaluator | Completed |
| M1 | Maintain unsupported standing for 30 s | **Passed: 3/3** |
| M2 | Perform controlled left/right weight-transfer cycles | **Blocked** |
| M3 | Hold single-leg balance | Not attempted |
| M4 | Take alternating steps in place | Not attempted |
| M5 | Short forward locomotion | Not attempted |
| M6 | Sustained 30-second walking | Not attempted |
| M7 | Optional robustness testing | Not attempted |

For M1, the robot had to remain upright for 30 measured seconds, with roll and pitch within 10°, pelvis height above 85% of neutral height, pelvis drift below 0.1 m, both feet loaded for at least 95% of the interval, and no falls, sustained excessive foot slip, non-foot ground contacts or actuator-limit violations.

M2 was deliberately stricter than simply leaning from one side to another: it demanded **three complete lateral load-transfer cycles**, including 0.5-second target-foot holds with **at least 85% of the measured total foot load at every sample**, continuous contact of the opposite foot during the hold, balanced returns, and full-interval safety and drift checks. The protocol did not accept a high *average* target-foot load if brief unloading of the other foot made the robot effectively enter single support.

Each stage needed **three fresh, sequential, complete validation trials** under identical frozen code, controller configuration, timestep, initialization procedure and robot assets. A successful tuning trial was not enough to advance.

### Keeping the agent away from its own scorekeeper

A previous [SO-101 agentic manipulation experiment](https://koziev.github.io/so101-lab/blog/2026/11/26/autonomous-harness-control-coding-agent-simulator-shortcut/) had demonstrated a serious failure mode: an agent made grasping easier by attaching an object to the gripper with a simulator constraint. In this experiment, the evaluation design received as much attention as the controller.

The project separated `controller/`—where the agent could develop policies—from `trusted/`, containing model loading, simulation, actuation bounds, metrics and evaluation. The agent produced a frozen protocol, file hashes, three-trial validation batches and a restartable supervisor. Human approval was required at consequential gates. The infrastructure itself underwent four review revisions. In particular, the fourth fixed a state-persistence defect that could otherwise have misrecorded completed validation batches after a supervisor restart.

The repository records **23 evaluator tests** and **52 supervisor/state tests** for the approved r4 infrastructure. This is a meaningful improvement over letting the agent freely edit the benchmark, but it is **not a security sandbox**: the controller still runs in-process, and the project's static source checks do not independently establish the absence of every prohibited runtime call. Those limits are explicitly acknowledged in the [r4 review](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/M0_REVIEW_R4.md).

## M1: the successful result—30 seconds of unsupported standing

The agent developed a two-foot standing controller and evaluated the frozen `stand_m1` implementation in three separate, sequential 30-second PyBullet runs. All three passed.

| Metric | M1 requirement | Observed in each validation trial |
|---|---:|---:|
| Measured duration | 30 s | **30.0 s** |
| Maximum absolute roll | ≤10° | **0.337°** |
| Maximum absolute pitch | ≤10° | **1.544°** |
| Minimum pelvis height | ≥0.85 × H0 | **0.9551 × H0** |
| Both feet loaded | ≥95% of measured interval | **96.97%** |
| Horizontal pelvis drift | ≤100 mm | **18.92 mm** |
| Maximum foot drift | No sustained drift beyond 30 mm | **5.44 mm** |
| Falls / non-foot ground contacts | 0 | **0 / 0** |
| Actuator-limit violations | 0 | **0** |

Each trial included 7,200 evaluation samples at 240 Hz after the 2-second settle period. The three recorded metric sets were identical, as expected from the same deterministic nominal initial conditions. **This demonstrates repeatability under that setup, not robustness to random pushes, varied terrain or changed starting postures.**

The standing controller also had limitations. Both feet were classified as loaded for 96.97% of the measured interval, but the longest brief loss of bilateral loading lasted **112.5 ms**. Left-foot load fraction averaged **0.481**, with a standard deviation of **0.143**, revealing substantial load oscillation despite very small torso motion. Some actuator saturation remained: **9.29%** of simulation steps had at least one command at its effort limit. Attempts to improve load symmetry through integral feedback proved unstable; a static 6 mm pelvis offset improved bilateral loading but increased ankle-roll saturation, so the baseline controller was retained.

The frozen checkpoint is available at [`artifacts/checkpoints/M1`](https://github.com/Koziev/so101-lab/tree/main/experiments/autoh2_v2/artifacts/checkpoints/M1), including [`m1_val_001_result.json`](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/artifacts/checkpoints/M1/m1_val_001_result.json), the matching results for trials 2 and 3, the saved controller configuration and checkpoint metadata. The [Stage 1 report](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/STAGE1_REPORT.md) documents the validation and development decisions.

The numerical outcome is unambiguous: **the agent built a controller that made the simulated H2 stand unsupported for 30 seconds within the specified limits**. It did not make H2 walk.

### Videos: unsupported standing from two viewpoints

The following recordings show the H2 standing during the development trial `m1_tuning_001`, viewed from the front and side. They illustrate the standing behavior; they are not recordings of the three formal M1 validation trials reported above.

#### Front view

<video src="/so101-lab/assets/autoh2_v2/front.mp4" controls width="100%"></video>

[Open front-view video](/so101-lab/assets/autoh2_v2/front.mp4)

#### Side view

<video src="/so101-lab/assets/autoh2_v2/side.mp4" controls width="100%"></video>

[Open side-view video](/so101-lab/assets/autoh2_v2/side.mp4)

## M2: why standing was not enough

Having achieved M1, the agent attempted quasi-static lateral load transfer with both feet planted. The early controller moved the pelvis sideways according to a prescribed schedule and used leg inverse kinematics to set joint targets. An initial control-schedule bug made return segments jump abruptly to the center; fixing it improved short runs, but did not satisfy M2.

The agent then explored lateral displacement and timing, waist and base roll, differential foot-height offsets, narrower stances, foot tilt, joint gains and damping, load feedback, deeper crouching and reaction-mass compensation. The original Stage 1 report documents **49 M2 tuning/screening trials**; the later feasibility and controller investigations added further trials.

One vital distinction emerged: **mean load transfer is not sustained load transfer**.

| Candidate | Best sustained 0.5-second target load fraction with opposite-foot contact | Hold-phase mean | Outcome |
|---|---:|---:|---|
| `m2_scan_N` | 74.1% | 73.8% | Contact preserved, insufficient transfer |
| `m2_scan_Q` | 71.9% | 79.2% | Contact loss and insufficient hold |
| `m2_scan_AE` | **76.8%** | 81.6% | Best pointwise hold, below 85% |
| `m2_scan_AF` | 38.3% | **84.6%** | High mean, but opposite foot unloads |

The best candidate with the required contact condition reached **76.8%** for the measured hold, short of the mandatory **85%**. A variant approached 85% *on average*, but repeatedly unloaded the opposite foot, invalidating the hold. The agent did not weaken the criterion, and **no M2 validation batch was opened**.

Early diagnostics showed an approximately **4 Hz oscillation** of lateral load and roll. The ankle-roll actuator frequently approached its **19 N·m** limit, and the nominal controller's foot-contact forces jumped between the two soles. The original diagnosis suggested that weak ankle-roll authority or unfavorable sole geometry made M2 physically impossible. That interpretation was plausible but premature.

## A useful negative result became a feasibility problem

Instead of simply increasing the ankle torque limits or widening the feet in the URDF, the agent was directed to investigate whether **any physically admissible static configuration** of the original model could support an 85/15 load split.

It built a separate static-equilibrium solver using SciPy's HiGHS linear programming, PyBullet kinematics and contact Jacobians. For each candidate posture, the solver distributed contact forces across points on the sole polygons while imposing gravity balance, unilateral contact, friction, joint-effort limits, desired normal-force shares and a center-of-pressure (CoP) margin. The outer optimization varied stance width, pelvis shift, crouch, waist/arm posture and foot orientation.

The key reported finding was that **85% static lateral load transfer was feasible** in the optimizer with the *unchanged* robot model:

| Quantity | Corrected 85% static solution |
|---|---:|
| Target-foot normal force share | 85% |
| Maximum joint effort-limit utilization | **6.25%** |
| Reported CoP margin | **23.9 mm** |
| Tangential friction utilization | **80% of μ = 0.5** |
| Force equilibrium residual | **0.063 N** |

The initial solver used independent friction-component bounds that could exceed the circular Coulomb friction cone diagonally. After review, the agent corrected this to a **conservative inscribed octagon**, and the 85% solution remained feasible. The successful static solutions used a **narrower stance and shifted the overall center of mass over the loaded foot**; they did not require the ankle-roll joint to provide a large moment at the edge of its effort limit.

This is a meaningful shift in the diagnosis. **The failed controller cannot be taken as evidence that the mechanical model makes M2 impossible.** The static results instead suggest a different posture and control architecture. They do **not** prove that the simulator can dynamically track the whole left-to-right transfer trajectory: static equilibrium for separately optimized postures is not a continuous, stable motion.

There are also remaining geometry-validation questions. Some values in the original broad sweep of CoP margins were larger than would be expected from the sole width described in the report; the corrected 85% result is more plausible, but the public report does not completely reconcile the earlier discrepancy or independently certify all contact-polygon geometry. The LP results are agent-reported and were not reproduced by an independent dynamics implementation. See [M2 feasibility report](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/M2_FEASIBILITY_REPORT.md) and [equilibrium artifacts](https://github.com/Koziev/so101-lab/tree/main/experiments/autoh2_v2/artifacts/m2_feasibility_sym).

## A second discovery: the PyBullet torque-control trap

During the same investigation, the agent tried to apply static-equilibrium feed-forward torques directly. It initially interpreted zero *reported* joint motor torques as evidence that the requested torques were not applied, and proposed restoring nonzero velocity-motor force limits before torque commands.

That proposed fix was unsafe for the experimental protocol: a velocity motor with nonzero force can **brake or hold joints**, introducing control effort not accounted for by the explicitly commanded torques. Instead of accepting the patch, we required an isolated, single-revolute-joint test with known inertia, no contact, no gravity and controlled initial velocity.

The agent's tests produced:

| Motor setup | Acceleration for +0.5 N·m, expected ≈5 rad/s² | Interpretation |
|---|---:|---|
| No appropriate motor initialization after reset | 0 | Default motor constraint suppresses motion |
| Zero-force velocity control before torque control | **4.99 rad/s²** | Explicit torque acts as expected |
| Zero-force velocity control each step | **4.99 rad/s²** | No hidden braking detected |
| Nonzero-force velocity control | 0 | Unwanted braking/holding |

In the test, `getJointState()[3]` could read zero even when the joint visibly accelerated under explicit torque. Consequently, that field alone was not a valid test of whether `TORQUE_CONTROL` physically worked. The correct scoped repair was to issue **`VELOCITY_CONTROL` with zero force immediately before `TORQUE_CONTROL`**, not to restore a nonzero motor force. The revised trusted actuation implementation passed the reported regression checks, and its manifest was re-frozen. See the [torque test](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/scripts/m2_torque_control_test.py) and [trusted plant code](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/trusted/plant.py).

This debugging episode illustrates a critical distinction in robot simulation: a plausible torque trace, a simulator API return value and the physical motion of a joint are not interchangeable evidence. The final repair preserved the zero-force default-motor disablement rather than allowing a hidden source of stabilization.

## Why M2 still did not pass

With the torque interface corrected and the static equilibrium reference available, the agent developed `wbc_m2` in [`controller/wbc.py`](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/controller/wbc.py). Despite its name, this was **not a full real-time contact-constrained whole-body inverse-dynamics QP**. It combined feasible posture references, planted-foot leg IK, position-control options, optional force feedback and LP-derived feed-forward torques.

The new position-mode controller could maintain an asymmetric pose without falling for a 10-second screening interval, but **could not keep the target load steady while preserving both contacts**. In the revised test the left-foot load fraction averaged **78.9%**, with a standard deviation of **27.9 percentage points**; the opposite foot lost contact for as long as **446 ms**, and ankle-roll saturation persisted.

The verified torque-mode actuator interface did not solve floating-base stabilization by itself. Pure equilibrium torque feed-forward led to collapse in approximately **0.5 seconds**. Adding joint-level PD at the tested gains still resulted in falls within **3 seconds**. Simple lateral force-feedback variations also fell.

These results suggest that a static torque vector plus individual-joint position correction cannot adequately regulate **floating-base pose, contact forces and internal force distribution simultaneously**. This is a diagnosis of the *tested controllers*, not a theorem that conventional model-based control cannot work. In particular, the experiment did not yet implement a complete constrained whole-body controller that jointly solves dynamics, foot-contact constraints, base stabilization and actuator bounds at each step.

The final state in [`artifacts/state.json`](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/artifacts/state.json) is `BLOCKED` at M2, and the **highest passed milestone remains M1**. The first Stage 1 report recorded 71 trials; the final supervisor state records **80 accounted trials**, **12 manual research iterations**, one agent session and approximately **6,411 seconds** of accounted wall time (about 1.78 hours). These figures describe the supervisor's recorded budget usage; they are not the total elapsed time spent in human review, discussion or external analysis. The experiment operator subsequently reported a total consumption of **424,638,321 tokens** (approximately 424.64 million) across M0, M1 and M2 by the DeepSeek V4.1 Flash orchestrator running in the OpenCode harness. The monetary API cost and the breakdown by input, output and cached tokens were not reported.

## What the experiment demonstrates

There are three separate conclusions, and they should not be conflated.

**First, the engineering and standing-control result is positive.** An LLM-driven coding agent built a substantial simulation, evaluator and supervisor stack, debugged the model and controller, and generated a 30-second unsupported humanoid standing controller that passed three frozen validation trials. No pretrained locomotion policy or RL training was involved.

**Second, the weight-transfer and walking objective remains unachieved.** None of the attempted M2 controllers met the strict bilateral-contact and load-hold criteria. Therefore `autoh2_v2` did **not** demonstrate stepping, walking, single-leg balance or robust humanoid locomotion.

**Third, the failed M2 result is informative.** The investigation exposed contact-force oscillation, the limitations of purely joint-level control for this setup, a misleading motor-torque telemetry field and a potentially serious simulator-actuation pitfall. Static feasibility analysis suggests the limiting factor need not be ankle strength or foot geometry. The most useful future model-based step is to implement a genuine contact-constrained whole-body controller rather than keep sweeping gains on the existing architecture.

A methodological lesson is equally important. Compared with the earlier agentic manipulation experiment, the new frozen evaluator and human approval gates prevented unsuccessful control from being relabeled as success, and prevented proposed modifications to the robot and actuator physics from silently changing the benchmark. This boundary was valuable even though the controller failed M2.

### Important limitations

- **Deterministic simulation:** The three M1 trials began from identical nominal initializations and yielded identical metrics. They were separate trial processes, but not a randomized robustness test.
- **URDF fidelity:** The loaded H2 model contains 3 kg of implicit mass on three links that lack explicit inertial data. No inference about the real robot's stability or actuator capability follows directly.
- **Incomplete trial-media publication:** The repository excludes the approximately 250 MB `artifacts/trials/` directory. The published M1 result JSONs and reports remain available in the M1 checkpoint, and two representative standing videos from `m1_tuning_001` are published separately under `docs/assets/autoh2_v2/`. The complete validation-trial recordings and per-step telemetry are not publicly included.
- **Evaluator isolation:** The trusted runner and file hashes improve auditability, but the controller executes in-process; forbidden runtime API use is not independently OS-sandboxed.
- **Feasibility versus motion:** A numerical static-equilibrium solution is not a demonstrated stable trajectory or proof of robust contact-force control.
- **Human contribution:** This was a supervised agent workflow. The human reviewer specified milestone gates, identified methodological defects and authorized the feasibility and torque-interface investigations. The result should not be presented as an unattended end-to-end autonomous discovery.

## Next: two branches, one benchmark

I am treating `autoh2_v2` as a completed, **partially successful research run**. Its M1 checkpoint, evaluator, corrected torque interface and static-equilibrium data will form a shared baseline for two new experiments.

**`autoh2_v3_wbc` — model-based whole-body control.** Explicitly provide the agent with the missing architecture: floating-base rigid-body dynamics, contact-force or wrench optimization, CoP/friction constraints, actuator-bounded torques and closed-loop base stabilization. The first target should be 30 seconds of torque-controlled standing; only then should it attempt stable 85/15 transfer. This tests the agent's implementation and debugging ability rather than its ability to invent the architecture unaided.

**`autoh2_rl` — reinforcement learning.** Train a policy using parallel simulation and a curriculum from standing and balance to stepping and walking. The aim is to determine whether learned control can achieve dynamic locomotion under the original model where procedural joint-level control failed. A learned walking policy might succeed without first satisfying the deliberately quasi-static M2 hold criterion, so both abilities should be reported separately. A common final evaluation in PyBullet will make the branches easier to compare.

The broader research question remains open: **how far can a general-purpose coding agent progress in robotics by implementing control algorithms, and when does it need a stronger control architecture or a trained policy?** In this experiment, the answer was a solid 30-second stand—and a precise boundary at sustained contact-aware lateral weight transfer.

## Reproducibility resources

- [Full `autoh2_v2` source and published artifacts](https://github.com/Koziev/so101-lab/tree/main/experiments/autoh2_v2)
- [Official Unitree H2 robot description](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/h2_description)
- [Master specification and milestones](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/autoh2_v2_master_specification.md)
- [M0 model audit](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/artifacts/model_audit_report.md)
- [Finalized r4 infrastructure review](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/M0_REVIEW_R4.md)
- [M1 validation results and controller checkpoint](https://github.com/Koziev/so101-lab/tree/main/experiments/autoh2_v2/artifacts/checkpoints/M1)
- [Stage 1 results and M2 parameter sweep](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/STAGE1_REPORT.md)
- [M2 static feasibility, friction and torque-interface analysis](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/M2_FEASIBILITY_REPORT.md)
- [Final supervisor state](https://github.com/Koziev/so101-lab/blob/main/experiments/autoh2_v2/artifacts/state.json)
