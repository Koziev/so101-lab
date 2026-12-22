---
title: "AutoRobot v6: Continuous Sokoban with Hierarchical Robot Control"
date: 2026-12-22
categories:
  - Robotics
  - Agentic AI
---

## Hypothesis

Can a locomotion policy learned through reinforcement learning be reused as a building block for a more complex robotic task, without retraining the policy itself?

In AutoRobot v6, we investigate this question using a quadrupedal Unitree Go2 robot and a physical, three-dimensional interpretation of Sokoban. The robot must navigate around obstacles, push movable wooden crates and park them in designated areas.

Instead of training a single neural network to solve the entire task, we construct a hierarchy of controllers. An AI research agent implements and evaluates the successive components in a physics simulator.

## TL;DR

We successfully reused the neural locomotion policy developed in AutoRobot v5.2 to push crates, correct their trajectories, navigate around obstacles and perform autonomous parking.

The final experiment integrates these capabilities into a procedural Continuous Sokoban baseline. In a scene containing five crates, five parking spots and fifteen obstacles, the robot successfully parked one crate without a safety violation in its best evaluated runs. Solving the entire scene remains an open problem.

<video src="/so101-lab/assets/autorobot_v6/continuous_sokoban_seed600_demo.recoded.mp4" controls playsinline preload="metadata" width="100%"></video>

[Open the video](/so101-lab/assets/autorobot_v6/continuous_sokoban_seed600_demo.recoded.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v6/continuous_sokoban_seed600_demo.recoded.mp4)

The demonstration uses scene seed 600 and a close, robot-following camera. The video illustrates successful crate manipulation within the larger task, rather than a solution of all five crates.

<!-- more -->

## From walking to manipulation

The starting point is the **exp006** neural locomotion policy trained from scratch using Proximal Policy Optimization (PPO) in AutoRobot v5.2. The preceding article describes its training, reward function, curriculum and evaluation:

[AutoRobot v5.2: An Autonomous Research Agent Trains a Quadruped Locomotion Policy from Scratch](https://koziev.github.io/so101-lab/blog/2026/12/22/autorobot-v52-an-autonomous-research-agent-trains-a-quadruped-locomotion-policy-from-scratch/).

That policy demonstrated a natural-looking gait and reliable obstacle-arena locomotion. In v6, its weights and observation/action interface remain unchanged. The research agent develops the higher-level software around it; **no additional reinforcement learning or fine-tuning is performed in v6**.

The experiments run in Isaac Lab using the Newton physics backend with MJWarp on a single NVIDIA RTX 5080. The locomotion actor executes at 50 Hz and receives velocity commands from the higher-level controllers. Its twelve outputs drive the robot's joint position targets.

## Continuous Sokoban

The final environment is a flat, wall-enclosed arena, 20 × 20 metres, visually divided into one-metre cells. It contains:

- 15 stationary obstacles, each measuring 0.5 × 0.5 × 1 m.
- Five freely movable wooden crates, each measuring 0.5 × 0.5 × 0.6 m and weighing 2 kg.
- Five blue parking spots, each covering a 1 × 1 m cell.

Unlike classical Sokoban, the robot's position and orientation, the crates' positions and orientations, and their contact dynamics are continuous. A crate can straddle the boundary between two cells, rotate, or drift sideways when pushed.

Consequently, a discrete solution is not sufficient. The system needs to find feasible pushing directions, bring the robot behind the appropriate crate face, execute the motion and verify that the physical outcome matches the intended result.

A parking operation is counted as successful only when the entire rotated footprint of the crate fits inside a target cell, the crate remains nearly stationary for at least two seconds, and the robot is upright and disengaged. Simply reaching the nominal target position is insufficient. Parked crates can also lose their parked status if subsequently disturbed.

## Hierarchical control

The implemented hierarchy separates strategic planning from the details of locomotion:

```text
Continuous Sokoban task planner
  |
  +-- Assign crates to parking spots
  +-- Select transport and parking segments
  |
Navigation and manipulation controllers
  |
  +-- Navigate to a feasible pushing pose
  +-- Push, stabilize and park the crate
  +-- Verify the physical outcome and replan
  |
Body-frame velocity commands (vx, vy, yaw rate)
  |
Frozen exp006 neural locomotion policy
  |
Go2 joint targets and simulated contact physics
```

The navigation and manipulation controllers use ground-truth simulator poses, obstacle geometry and contact measurements. In this experiment, camera images serve only to record demonstrations; the high-level controller is not a learned visual navigation policy.

This separation allows us to evaluate the feasibility of the hierarchy without simultaneously introducing errors from visual perception or imitation learning.

## F1 — Can the robot push a crate?

The first experiment isolates a fundamental question: can a quadruped trained solely for locomotion move a crate by making physical contact with it?

The answer is yes. All twenty replication trials demonstrated physical pushing. However, none satisfied the controlled-pushing or precise-parking criteria.

A small offset between the contact point and the centre of the crate produces torque, causing the crate to rotate and deviate from the desired trajectory. As the robot continues to walk forward, even a modest deviation can accumulate into a large positioning error.

<video src="/so101-lab/assets/autorobot_v6/F1_video.mp4" controls playsinline preload="metadata" width="100%"></video>

[Open the video](/so101-lab/assets/autorobot_v6/F1_video.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v6/F1_video.mp4)

## F1.1 — Active crate stabilization

The next stage adds a closed-loop manipulation controller. Instead of continuously pushing the crate toward the target, the robot performs shorter pushes, observes the resulting displacement and orientation, and adjusts its position and heading.

The selected controller substantially reduces lateral deviation. In the ten final evaluation scenes, it achieves seven controlled pushes and six verified parkings, with no safety violations. Mean maximum lateral deviation decreases from approximately 0.61 m for the reference controller to 0.21 m.

The original reliability target is not yet met, but the experiment establishes a useful elementary manipulation skill.

<video src="/so101-lab/assets/autorobot_v6/F1_1_video.mp4" controls playsinline preload="metadata" width="100%"></video>

[Open the video](/so101-lab/assets/autorobot_v6/F1_1_video.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v6/F1_1_video.mp4)

## F2 — Navigation and manipulation integration

The third stage removes the assumption that the robot is initially positioned directly behind the crate.

A geometric navigation controller uses A* search on a fine planning grid, continuous collision checks and path smoothing. It approaches the selected crate face through an appropriate staging pose and transfers control to the manipulation skill without resetting the simulator.

The navigation component succeeds in all ten navigation-only tests, and all ten full-task trials achieve a valid navigation-to-manipulation handover. Three of the ten full tasks result in independently verified parking, without a recorded physical safety violation in that suite.

The result suggests that integrating navigation and manipulation is feasible, but accurate physical manipulation remains the main bottleneck.

<video src="/so101-lab/assets/autorobot_v6/F2_video.mp4" controls playsinline preload="metadata" width="100%"></video>

[Open the video](/so101-lab/assets/autorobot_v6/F2_video.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v6/F2_video.mp4)

## F2-R — Improving manipulation reliability

A separate experiment investigates early drift detection, shorter contact-aware pushes and precision parking. The research agent also identifies and corrects a state-machine defect in an earlier recovery implementation.

On a new set of ten paired evaluation scenes, the revised controller achieves four verified parkings, compared with one for the preceding baseline. Controlled-pushing success increases from three to six, with ten valid handovers in both cases.

However, the explicit lateral-recovery procedure fails all six dedicated recovery trials. One full-task trial also ends in a fall during post-parking cleanup. These results do not establish fully reliable manipulation or prove that the revised controller is universally superior. The selected version nonetheless provides a useful basis for the subsequent integration experiment.

<video src="/so101-lab/assets/autorobot_v6/F2_R_video.mp4" controls playsinline preload="metadata" width="100%"></video>

[Open the video](/so101-lab/assets/autorobot_v6/F2_R_video.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v6/F2_R_video.mp4)

## F3 — Integrating Continuous Sokoban

The final stage combines the task planner, navigation controller and manipulation skill. The planner assigns crates to targets, generates candidate straight or L-shaped routes with feasible pushing faces, checks swept clearances, and replans after failed or incomplete manipulation segments.

An isolated straight-line parking task is successfully solved in a recorded attempt. A task requiring a change of pushing direction completes its initial transport segment but does not complete the entire route.

In the fixed full-arena scene (seed 600), two evaluated attempts achieve one independently verified parked crate without safety violations. The best recorded outcome ends with the robot unable to establish sufficient clearance to navigate to the next crate. In the randomized scene (seed 700), the robot completes a short transport segment but subsequently makes unauthorized contact with a crate; no crate is parked.

The demonstration at the beginning of this report is a separate, closer-camera recording of the seed-600 scene. The full five-crate problem is not solved. The outcome is a working hierarchical prototype and a concrete demonstration of its principal limitations.

## What did we learn?

| Stage | Main outcome |
| --- | --- |
| F1 | Physical pushing demonstrated in 20/20 replication trials; no controlled pushing or precise parking. |
| F1.1 | 7/10 controlled pushes; 6/10 verified parkings. |
| F2 | 10/10 valid navigation-to-manipulation handovers; 3/10 verified parkings. |
| F2-R | 4/10 verified parkings versus 1/10 for the paired baseline; recovery still unreliable. |
| F3 | 1 of 5 crates parked in the best fixed full-scene evaluations; full puzzle unfinished. |

The stages use different task distributions and difficulty levels. The table summarizes the milestones rather than providing a directly comparable learning curve.

One of the most interesting findings is that good locomotion does not necessarily imply good manipulation. The exp006 policy excels at forward walking, but slow motion, stationary holding, reverse motion and turning in the immediate vicinity of an object are less dependable. Once a crate has been parked, these limitations make it difficult for the robot to move away safely and approach the next crate.

The final integration passed 51 automated CPU tests, and the F3 campaign verified 16 recorded evaluation videos. F2, F2-R and F3 together consumed approximately 1.82 GPU-hours, within their combined two-hour allowance. This figure excludes the earlier F1/F1.1 experiments and the subsequent demonstration recording.

## Next steps

Rather than making the procedural navigation controller increasingly elaborate to compensate for the locomotion policy's limitations, the next iteration should train a more versatile low-level policy. Important capabilities include:

- Reliable standing and low-speed motion.
- Controlled forward and backward walking.
- Clockwise and counterclockwise turns in place.
- Left and right lateral movement.
- Smooth transitions between movement commands.

More demanding capabilities, such as climbing stairs and jumping, can be investigated in later locomotion experiments.

Another direction is to use the procedural hierarchy as a teacher for supervised training of a visual Navigation Policy. This would replace privileged simulator state with camera observations and potentially a short history of frames and commands. Dataset generation is deferred until the teacher can execute its tasks substantially more reliably.

**AutoRobot v6 establishes a baseline for hierarchical robotic control:** a frozen learned locomotion policy can be composed with planning and feedback controllers to perform physical object manipulation. It also exposes the limitations that must be addressed before progressing to robust multi-object manipulation or a learned visual navigation policy.
