# Physical environment
**Reusable specification v1.0**

## Robot and simulator

Use the Unitree Go2 quadruped in a 3D physics-based simulator with rigid-body dynamics and contact/friction. Use the existing Isaac Sim / Isaac Lab installation (`env_isaaclab`), its verified supported backend, original Go2 asset and motor/actuator model. Represent the real robot's articulated mechanics as closely as the installed model allows; simulation is not an exact replica of real hardware. Document asset/URDF/USD source/revision, link masses and inertia, joint names/order/axes/ranges, default pose, PD gains, effort and velocity limits, latency/decimation, friction, contact configuration and any approximation.

The audited v8 backend was Isaac Lab 3.0 kitless, Newton/MJWarp; installed imports and actual effective configs are authoritative. Do not change backend or install a reference release as part of a task without approval.

## Default arena profile

| Parameter | Default |
|---|---|
| Arena inner dimensions (`NN`) | 20 m × 20 m |
| Floor | Flat, rigid, horizontal |
| Perimeter | Fixed closed collision fence, nominal height 1 m |
| Fixed obstacle count (`KK`) | 10 |
| Obstacle shape | Rectangular rigid prism, 0.5 m × 0.5 m footprint, 1 m height |
| Obstacle placement | Pseudorandom, seeded, no overlap, valid traversable routes; nominal edge-to-edge gap at least 1 m |
| Navigable grid | 1 m × 1 m cells for occupancy/coverage bookkeeping, not a physical constraint on movement |
| Episode duration | 20 s |
| Physics step | 0.005 s (200 Hz) |
| Policy step | 0.020 s (50 Hz, decimation 4) |

Obstacles and fence must be visually distinguishable from the ground, e.g. gray concrete. Geometry/collision and visual meshes must agree. Obstacle clearance and robot reset clearance are distinct; explicitly define and verify both. Retain the audited v5.2/v8 layout generator, map pool, passable/start-valid masks, fence geometry and reset distribution for baseline-controlled experiments. Do not silently change a collision shape, map or sampling distribution to match a nominal default. If actual inherited fence height/clearance differs from the generic defaults, document the measured value; the active baseline-preservation requirement takes precedence when comparing frozen recipes. Test intended traversability and valid start poses.

Generate all training and evaluation maps deterministically from the specified manifests. Never use a final holdout layout for training or development. Physical velocities/positions are continuous even though the coverage oracle uses a discrete map.

## Environment profiles and hierarchy

An active campaign declares the task profile and command source. Do not introduce other profiles simply because they are listed here.

- **Arena coverage:** a map-aware oracle uses simulated pose and map data, navigates around obstacles, and outputs a velocity command. It rewards first visits to unoccupied cells when the baseline includes coverage rewards; repeated visits are not new coverage. The oracle is not a learned locomotion policy or visual navigation model. Keep its actual inherited coverage definition and metrics in controlled comparisons (coverage ratio is not necessarily the fraction of all 400 cells).
- **Open flat diagnostic:** identical robot/physics, no obstacles in the motion test area, prescribed velocity and initial conditions.
- **Manipulation / precision / step profiles:** future optional configurations for crate pushing, near-object disengagement, stair/limb-pair transfers. Require explicit geometry, friction, clearance, task and success definitions. They do not form part of ordinary locomotion qualification.

## Physical integrity

Apply actions solely through the validated actuator interface. No kinematic translation, hidden external forces, servo-state corrections, teleportation within a test, disabling contacts, or swapping checkpoints to obtain successful footage. Reset only at explicitly defined episode boundaries. Use physics sensors to measure ground support, collisions and task outcomes. Exclude obstacle/wall force from load-bearing ground support; report actual units and sampling cadence. If self-collision is disabled in the original comparison asset, preserve that for a controlled replication and label inter-limb separation/crossing as a geometric proxy, not actual collision detection. Do not improve apparent results by modifying evaluation physics.

Simulation only. Real-robot execution and safety certification are out of scope.
