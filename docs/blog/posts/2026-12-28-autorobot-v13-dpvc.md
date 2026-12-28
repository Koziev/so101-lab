---
title: "AutoRobot v13: Dual-Point Velocity Conditioning for Quadruped Locomotion"
date: 2026-12-28
slug: autorobot-v13-dual-point-velocity-conditioning-for-quadruped-locomotion
categories:
  - Robotics
  - Agentic AI
---

## Motivation and hypotheses

The earlier AutoRobot experiments produced convincing walking policies for the simulated Unitree Go2, but training the same policy to rotate in place, strafe, and perform precise maneuvers near objects proved much harder. In the continuous Sokoban experiment (AutoRobot v6), these limitations complicated the higher-level manipulation controller [1, 2].

AutoRobot v13 investigates **Dual-Point Velocity Conditioning (DPVC)**: instead of specifying only a desired velocity at the center of the robot, specify desired velocities at two distinct points on its body, near the head and the rear.

The four experimental rounds tested the following hypotheses:

- A continuous two-vector command interface can express a broad range of planar movements without adding discrete movement-type switches to the locomotion model.
- Curriculum learning, changes to direction/speed tracking rewards, and broader command sampling can improve the acquisition of those movements; repeating training with different seeds can reveal sensitivity to the training process.
- Adding vertical components to the two vectors might extend the same interface to deliberate changes of body posture.
- A zero-motion command, possibly assisted by external positional feedback, might support dynamic stopping and stable pose retention without a separate locomotion policy.

All four rounds used PPO [3] in Isaac Lab, with fresh policy initializations and a single RTX 5080. An OpenCode research agent implemented and evaluated the experimental configurations. The trained controller, not the LLM, operated the robot's joints at 50 Hz.

## TL;DR

**Planar DPVC is the principal success of AutoRobot v13.** A single learned locomotion policy demonstrates forward walking, curved motion, in-place turns, lateral shifting, and rotation around different points on the robot's body. These movements are expressed through different combinations of the same two velocity vectors, not through separate categorical inputs to the model.

The best visual demonstration is **exp011, seed 111**. Training remains sensitive to random seeds, and the strongest candidate did not pass the complete strict holdout suite. Spatial DPVC and dynamic STAY did not produce sufficiently reliable policies. These negative results motivate a hierarchical architecture in which a Planner selects specialized policies for more complex motor skills.

<video src="/so101-lab/assets/autorobot_v13/exp011_seed111_command_sequence.mp4" controls playsinline preload="metadata" width="100%"></video>

*AutoRobot v13, exp011, seed 111 (model_1000): forward movement, clockwise and counterclockwise circular walking, in-place rotation in both directions, left and right strafing, and turns around vertical axes through different parts of the body.*

[Open the video](/so101-lab/assets/autorobot_v13/exp011_seed111_command_sequence.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v13/exp011_seed111_command_sequence.mp4)

<!-- more -->

## 1. Dual-Point Velocity Conditioning

Let the front and rear reference points be fixed relative to the torso. In an idealized planar model, the desired velocity at either point is obtained from the body's translational velocity and yaw rate:

```text
v_front = v_center + omega * (ez × r_front)
v_rear  = v_center + omega * (ez × r_rear)
```

Here, the position vectors `r_front` and `r_rear` are relative to the reference center, and `ez` is the vertical unit vector. The relation is ordinary rigid-body kinematics [4, 5]; the experiment investigates using it as a locomotion command interface. For compatible planar vector pairs, the command is equivalent to the three degrees of freedom of a planar body twist. The actual planar policy uses a three-axis representation of this command; the vectors are velocity targets, not forces applied to the robot.

| Desired movement | Front vector | Rear vector |
| --- | --- | --- |
| Forward or backward | Same longitudinal velocity | Same longitudinal velocity |
| Strafe left or right | Same lateral velocity | Same lateral velocity |
| Turn in place about the torso midpoint | Lateral velocity | Opposite lateral velocity |
| Pivot around the front | Zero | Tangential velocity |
| Pivot around the rear | Tangential velocity | Zero |
| Follow a curve | Translation plus rotation | Translation plus rotation |

The key benefit is **compositional command generation**. A higher-level controller can calculate the pair for a chosen instantaneous center of rotation, then continuously vary the vectors to change the maneuver. It need not select a separate turn or strafe mode inside the neural network. A finite rotation angle or displacement can be handled by an outer feedback loop.

Related work on rigid-body point velocities provides the mathematical foundation [4, 5]. Existing learned locomotion systems demonstrate diverse behavior using body-velocity commands, explicit behavior conditioning, or learned gait transitions [6, 7]. The present study does not claim that planar motion requires a new degree of freedom, or that DPVC has been proven superior to conventional twist conditioning in a matched ablation. Its contribution here is an empirical demonstration and a convenient geometric interface for composing motion commands; the related work reviewed did not establish an identical two-point-conditioned Go2 training setup.

## 2. Main experimental results

| Hypothesis / campaign | Outcome |
| --- | --- |
| Planar DPVC (Round 1) | Promising unified locomotion, notably exp003 seed 72. |
| Curriculum, reward scheduling, and new seeds (Round 2) | Some good gaits; explicit backward commands were important for learning backward movement. Strong seed dependence persisted. |
| Pivot maneuvers (Round 3) | Exp011 seed 111 demonstrated the broadest visually convincing set of planar maneuvers, including pivots. |
| Spatial DPVC and pose holding (Round 3) | Unsuccessful as a general-purpose extension: abnormal gaits, poor tracking and unstable posture. |
| Dynamic STAY (Round 4) | External feedback reduced positional drift, but no policy qualified for reliable stopping, holding and resuming movement. Ordinary locomotion also deteriorated. |

The distinction between demonstration and qualification matters. Exp011 seed 111 passed only 48 of 280 strict independent test cases in its full evaluation. In Round 4, none of five fresh starts qualified, and neither zero-command nor feedback-assisted STAY passed the 120-second full-sequence endurance tests. A convincing video establishes that a capability can emerge; it does not establish reliable execution across all settings.

## 3. Peculiar gaits discovered by PPO

An unexpected result of the series is the variety of movement patterns discovered by reinforcement learning. Even with the same experimental configuration, independent random seeds can yield very different behaviors. These include asymmetrical hind-leg use, front-limb-driven hopping with largely inactive hind limbs, and bounding or gallop-like movements.

<video src="/so101-lab/assets/autorobot_v13/peculiar_gaits.mp4" controls playsinline preload="metadata" width="100%"></video>

*Nine selected demonstrations of peculiar or degenerate gaits from the experiments. Source recording filenames, as supplied for the compilation, are listed below.*

[Open the video](/so101-lab/assets/autorobot_v13/peculiar_gaits.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v13/peculiar_gaits.mp4)

```text
v13_exp001_seed72_command_sequence.mp4
v13_exp002_seed73_command_sequence.mp4
v13_exp005_seed72_command_sequence.mp4
v13_exp007_seed81_command_sequence.mp4
v13_exp008_seed74_command_sequence.mp4
v13_exp009_seed81_command_sequence.mp4
v13_exp012_seed110_command_sequence.mp4
v13_exp012_seed111_command_sequence.mp4
v14_exp014_seed120_command_sequence.mp4
```

The final filename retains its supplied prefix; exp014 seed 120 belongs to the v13 Round 4 experiment.

These examples illustrate how a policy can make progress on a numerical objective without acquiring the intended gait. Random initialization is a plausible contributor, but a seed also affects sampling and exploration, and reward design and curricula may favor undesirable movement strategies. We have not isolated a single mechanism responsible for the recurring asymmetries.

Seed-to-seed variability and initialization choices are documented challenges in deep reinforcement learning [8, 9]. Task symmetry can mitigate some motion artifacts [10], and practical quadruped training reports describe similar cases of velocity tracking through undesired foot movements [11]. Style-based rewards offer another approach to encouraging particular contact and gait patterns [12].

Not every unusual movement is necessarily useless. A coordinated bounding or galloping gait may be a useful specialist policy at higher speeds. The emergence of gait transitions has been investigated in prior quadruped research [7, 13]. Our video compilation is qualitative evidence of such candidates; further work would have to establish speed, stability, energy efficiency and contact timing before identifying a functional running gait.

## 4. Conclusions and future direction: specialized motor policies

Extending the planar vectors to three dimensions was not a successful way to add general posture control in this campaign. Two spatial point velocities also cannot uniquely specify an arbitrary rigid-body twist: rotation about the line connecting the two points is unobservable from those velocities alone [5]. More importantly, physically meaningful maneuvers depend on contact geometry, support and the robot's current state.

The following motor programs were **not investigated in v13**:

- Ascending and descending stairs.
- Jumping over obstacles.
- Locomotion on inclined and undulating surfaces.
- Recovery after a fall.

The planned direction is therefore to keep DPVC as the interface for ordinary planar locomotion and develop additional, task-specific locomotion policies for these skills, rather than immediately attempting to fit every behavior into one network. The negative spatial DPVC results motivate this engineering choice, but do not prove that a unified model is impossible. Previous research demonstrates both rich single-policy behavior families [6] and specialized skills with higher-level coordination [14, 15].

A higher-level **Planner** will select the appropriate policy and set its parameters. Switching between policies safely and smoothly is itself an important research problem: a handover should account for the current body state, foot contacts, gait phase and the ability of the receiving policy to stabilize the robot. Work on coordinated learned skill transitions provides a particularly relevant precedent [15].

AutoRobot v14 begins by testing the frozen exp011 seed 111 policy on inclined and undulating surfaces, without fine-tuning, to establish how far the existing controller generalizes. Future Planner experiments will build on verified capabilities rather than assuming that every demonstrated movement is robust.

All AutoRobot v13 results reported here are simulation results. No real-robot validation or claim of scientific novelty over all prior locomotion work is made.

## References

1. Koziev, I. (2026). [AutoRobot v5.2: An Autonomous Research Agent Trains a Quadruped Locomotion Policy from Scratch](https://koziev.github.io/so101-lab/blog/2026/12/22/autorobot-v52-an-autonomous-research-agent-trains-a-quadruped-locomotion-policy-from-scratch/). SO-101 Lab.
2. Koziev, I. (2026). [AutoRobot v6: Continuous Sokoban with Hierarchical Robot Control](https://koziev.github.io/so101-lab/blog/2026/12/22/autorobot-v6-continuous-sokoban-with-hierarchical-robot-control/). SO-101 Lab.
3. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv:1707.06347.
4. Lynch, K. M., & Park, F. C. (2017). [Modern Robotics: Mechanics, Planning, and Control, Chapter 3: Rigid-Body Motions](https://doi.org/10.1017/9781316661239.006). Cambridge University Press.
5. Akella, P., O'Reilly, O. M., & Sreenath, K. (2019). [Controlling the Locomotion of Spherical Robots or Why BB-8 Works](https://hybrid-robotics.berkeley.edu/publications/JMR2019_Spherical_Robot_Locomotion.pdf). *Journal of Mechanisms and Robotics*. Sections 3–4 discuss specifying the velocities of points on a rigid body; the robot and control problem differ from DPVC.
6. Margolis, G. B., & Agrawal, P. (2023). [Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior](https://proceedings.mlr.press/v205/margolis23a.html). *Proceedings of the 6th Conference on Robot Learning*, PMLR 205, 22–31.
7. Shafiee, M., Bellegarda, G., & Ijspeert, A. J. (2024). [Viability leads to the emergence of gait transitions in learning agile quadrupedal locomotion on challenging terrains](https://pubmed.ncbi.nlm.nih.gov/38594288/). *Nature Communications*, 15, 3073.
8. Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). [Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560). *AAAI Conference on Artificial Intelligence*.
9. Andrychowicz, M., et al. (2021). [What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study](https://arxiv.org/abs/2006.05990). *ICLR*.
10. Mittal, M., Rudin, N., Klemm, V., Allshire, A., & Hutter, M. (2024). [Symmetry Considerations for Learning Task Symmetric Robot Policies](https://arxiv.org/abs/2403.04359). *ICRA*.
11. Rodriguez, L. (2026). [Teaching Spot to Walk, Navigate, and Dodge with RL](https://www.ekumenlabs.com/blog/posts/teaching-spot-to-walk-navigate-dodge-with-rl/). Ekumen engineering blog.
12. Kim, G., Lee, Y.-H., & Park, H.-W. (2025). [A Learning Framework for Diverse Legged Robot Locomotion Using Barrier-Based Style Rewards](https://arxiv.org/abs/2409.15780). *ICRA*.
13. Yang, Y., Zhang, T., Coumans, E., Tan, J., & Boots, B. (2022). [Fast and Efficient Locomotion via Learned Gait Transitions](https://proceedings.mlr.press/v164/yang22d.html). *Proceedings of the 5th Conference on Robot Learning*, PMLR 164.
14. Hwangbo, J., et al. (2019). [Learning agile and dynamic motor skills for legged robots](https://doi.org/10.1126/scirobotics.aau5872). *Science Robotics*, 4(26), eaau5872.
15. Yu, W., Acero, F., Atanassov, V., Yang, C., Havoutis, I., Kanoulas, D., & Li, Z. (2026). [Discovery of skill-switching criteria for learning agile quadruped locomotion](https://doi.org/10.3389/frobt.2026.1697159). *Frontiers in Robotics and AI*, 13.
