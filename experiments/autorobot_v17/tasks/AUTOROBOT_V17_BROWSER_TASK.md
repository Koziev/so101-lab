# AutoRobot v17 — Browser-native hierarchical Go2 control
## V17-WEB-C01: WebAssembly transfer and real-time performance qualification

### 1. Research objective and scope

Demonstrate that the already trained AutoRobot Go2 hierarchical control system can execute in real time, entirely inside an ordinary desktop web browser. This is the next experiment after V17-SIM2SIM-C01 and its successful camera correction. Implement a runnable local web application suitable for later static hosting in so101-lab (GitHub Pages), not a video player, remote viewer, Python physics server, or prerecorded trajectory animation.

The browser itself must run MuJoCo physics, learned policy inference, actuator dynamics and the existing procedural Scheduler, and render the resulting state. Test feasibility on the user's Ubuntu workstation. Isaac Lab, PyTorch and Python may be used for offline export and qualification only; after loading the web bundle, the browser must not need a Python process, GPU inference server, API key, remote LLM, or network RPC.

**Primary hypothesis:** one complete Go2 robot with the six frozen actors and existing Scheduler can be simulated at its original 50 Hz control frequency, with independently paced interactive rendering. Establish quantitative evidence, not just apparent movement.

This is an engineering transfer, not policy training, reward optimization, a new Planner, or qualification for physical robot deployment. Do not repair learned recovery/stabilization/posing failures or alter earlier native outputs in this round. DLC, running, obstacles, stairs, incline qualification, arbitrary fall recovery, and high-level planning are outside the scope. Leave public deployment for human review.

### 2. Frozen reference and provenance

Work in `~/polygon/autorobot_v17`. Read the existing native implementation, V17-SIM2SIM-C01 report, its camera-fix report, original source manifests, source contracts and R1.5 protocol. Use resolved paths and content hashes, not guessed checkpoint locations.

Authoritative references:
- `configs/manifest_frozen_sim2sim.json`: SHA-256 `a24383273c40b7454fb33b6f65792697c8b901e2a6ba30e2557945b3d674683f`.
- `configs/manifest_frozen_r15.json`: SHA-256 `85cd5aa3a2b49786ba49dabe79b1c2e79d09a71944b4ed2ece8958e22990f3d6`.
- `configs/protocol_frozen_r12.json`: SHA-256 `865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518`.
- `sim2sim/` native source, especially runtime.py, session.py, actuator.py, parity.py, and camera-fixed video.py; `sim2sim/assets/go2_native/scene.xml` and relative assets.
- `output/V17-SIM2SIM-C01/`: native measured reports, parity tests and reference trajectories; camera-fix report and corresponding manifests. Audit the intentional video.py camera correction separately from the original frozen record, without rewriting historical hashes.

Use the same six frozen actor checkpoints:

| Actor | Source/identity | SHA-256 |
| --- | --- | --- |
| WALK_DPVC | v14 terrain-aware reference | afc1b89cbec595b3b09c0b3c6540314b236bcf4bf1a68df5c832e50fcd925d3c |
| KEEP_POSE | v15 DPPC-C03 B, exp008 seed193, checkpoint 800 | 86c41f8510401535613f77b98505ba12578b43fded9876d22ecf8e16f412f541 |
| RECOVER_BACK | v16 learned back recovery | c1385fc64f712778cb06abd57806dfb0006db76fe6ff12232fd6a00e41df70fb |
| RECOVER_LEFT | v16 learned left recovery | f13ae553ecfa2d62bd0a57047bb5bce7af4ffca2117397817d0ab30e070e0a7d |
| RECOVER_RIGHT | v16 learned right recovery | c8e1f4270c4b14b8a22407dc1c5cb2797617ce4da6a4bd2db00b2e1077efaa65 |
| RECOVERY_STABILIZE | v16 learned stabilizer | 25f2dbdfa421aae6c60ff1b2698c49d37b52c79d638d45f1b321873c46844e13 |

If a hash or path is inconsistent, diagnose it rather than silently selecting a new actor. The frozen manifest and actual runtime source are authoritative. All exported formats must retain the exact weights and equivalent computation.

R1.5 main uses pure in-place angular rate ±0.675 rad/s (not the older optional ±0.45 control). Native MuJoCo baseline:

| Frozen case | Isaac R1.5 | Native MuJoCo | Native duration |
| --- | --- | --- | ---: |
| back_171003 | Full success | 10/10 WALK; final SIT timeout | 72.36 s |
| side_right_171022 | Full success | Recovery timeout before stabilization | 40.00 s |
| side_left_171011 | Full success | Full strict success | 74.08 s |

These known limitations are not failures of the web port by themselves. The browser need not magically cure them. Freeze the primary cases before seeing web outcomes; include all three.
The native offline CPU benchmark: RTF 7.16, actor p50 1.719 ms, complete tick p50/p95/p99 2.765/2.940/3.301 ms, 0% ticks >20 ms, peak RSS 448.7 MB, original asset bundle approximately 28.5 MB. Software rendering ~151.7 ms/frame, 1280×720. Use these as reference, not as browser performance claims.

### 3. Budgets, environment and constraints

Proposed campaign budget, effective only upon explicit human authorization in the launch instruction:
- Up to **2 hours total wall time**, including investigation, installation of project-local browser dependencies if necessary, builds, tests, and reports.
- **0 GPU-hours of training or accelerator inference.** Browser WebGL hardware rendering on RTX 5080 or the existing desktop graphics device is permitted for testing; log actual device and graphics-active time. Do not launch CUDA training or inference, use RTX 3090 for compute, or change GPU/driver settings. Optional WebGPU inference is deferred unless separately approved.
- No paid API calls initiated by the implementation; OpenCode's existing provider use is separate. No runtime external AI services.
- Preserve the existing env_isaaclab, native simulator, all policy files, original v17 configs, output and sources. Read previous projects only. No system-wide installation, apt, sudo, global npm, modifications of shell startup files, drivers, system configuration, or files outside the working directory. Do not alter browser global settings or security restrictions. Use an isolated browser test profile under the campaign directory when applicable.
- Inspect existing Node/npm, browser, Python exporter and toolchains. If explicitly approved for this campaign, acquire only the necessary pinned dependencies and build/test tools into the project directory (including npm cache, browser/test cache, local toolchain if needed); retain lockfile, resolved versions, licenses and acquisition sources. No environment upgrades. Do not install Python dependencies into env_isaaclab. Prefer existing tools. If a necessary dependency or browser cannot be obtained within those rules, stop at the relevant blocker and report exact next action for the user.
- Do not modify or publish to the GitHub repository. Build under `web/`, reports and measurements under `output/V17-WEB-C01/`. Before and after, hash the prior source, configs and actors to verify they were retained.
- Agent must run bounded foreground or explicitly monitored jobs, maintain status/progress with current stage and ETA when measurable, and stop all tasks at completion. Write RUN_COMMANDS.md with actual reproducible commands, not hypothetical flags. Leave the local demo runnable.

### 4. Stage A — browser architecture and dependency preflight (target 10–20 min)

Read:
- mjswan: https://github.com/ttktjmt/mjswan and https://mjswan.readthedocs.io/
- MuJoCo: https://github.com/google-deepmind/mujoco and https://mujoco.readthedocs.io/en/latest/programming/
- MuJoCo web-viewer distinction: https://mujoco.readthedocs.io/en/latest/studio/web_viewers.html
- ONNX Runtime Web: https://onnxruntime.ai/docs/tutorials/web/
- Three.js: https://threejs.org/docs/

mjswan is a candidate framework for fully client-side MuJoCo WASM, policy inference and Three.js visualization. Investigate whether its actual installed/versioned interfaces support custom six-actor switching, per-policy observation layouts and history, the original actuator, contact APIs and scheduler. Do not assume its standard single-policy/demo interface is equivalent. If adaptation would be excessive or hide essential physics/control semantics, prefer a small directly integrated MuJoCo WASM + ONNX Runtime Web + Three.js implementation.

Select a tested browser-compatible MuJoCo build with appropriate exposed functions, record exact version and comparison with native MuJoCo (verify actual installed native version). Verify license and asset redistribution requirements. Use official maintained releases where available. If essential API functions are unavailable, consider a thin local binding using an approved available build toolchain; do not silently substitute guessed contact forces or relax safety predicates.

Record the architecture selection and reasons, dependency versions, actual browser/OS/CPU/GPU information, assets and licenses, intended static-hosting path, and potential limitations before full testing. Preserve the native physical model. Separate renderer from physics from the beginning.

### 5. Stage B — portable actor, simulator and Scheduler qualification

#### Physics and state
Copy the audited native MJCF and referenced meshes/textures into a self-contained bundle with relative paths. Reuse 30×30 m flat arena, 0.5 m perimeter fence, 19-body Go2, twelve canonical named joints, source inertias and contact geometry. Preserve all physical properties, joint limits, gravity, contact solver, friction, masks and damping settings; browser visual styling must not change collisions. Record compiled model audit (dimensions, body/joint/actuator/geom names, masses, limits, solver, frames, sensors, collision groups). Where WASM differs numerically or in version, disclose explicitly; no arbitrary tuning.

The physical timestep is 0.005 seconds; each 0.020 s control step contains exactly four physics substeps. Use source-equivalent DC motor PD and torque-speed envelope recomputed every substep with held desired joint target, using actual current joint position/velocity. Preserve exact signs, units, ordering, limits, saturation, floating-point conventions, source zero passive damping, and history updates. Read session.py and actuator.py rather than relying solely on this description.

Export representative native state and torque fixtures, including nonzero joint velocity, near limits, saturated commands, multiple root yaw/roll orientations, ground/wall contacts and contact-force sign/order. Verify actual MuJoCo contact force reconstruction (`mj_contactForce` or equivalent verified binding), foot/body/ground aggregation and all contact-dependent guards. Do not use contact presence alone in place of force thresholds. Compare model and static state values and actuator calculations against native reference; identify tolerance and reason (e.g. FP32 target math vs double engine state). Do not claim matched safety logic if contact APIs are missing. If contact-sensitive end-to-end testing is blocked, report the partial result separately and stop before claiming full qualification.

#### Actor inference and observation/action contracts
Use the existing PyTorch runtime in an offline exporter to generate ONNX actors for inference on CPU via ONNX Runtime Web/WASM, if supported. Native ONNX Runtime was absent in previous campaign; it is not required for generating PyTorch reference fixtures or testing ONNX outputs in browser. No stochastic sampling, weight compression, retraining, or architectural changes for primary comparison. If exporter compatibility prevents ONNX, a small mathematically equivalent CPU typed-array MLP runtime is an acceptable documented fallback only if tested against native actor outputs including activation/normalizer and output transforms. Inference must execute live from simulation state, not from stored trajectory actions.

Maintain adapters for all six actors, preload models and warm up all actors before timed episodes. Exact contracts include:
- WALK_DPVC: 49D, planar dual-point velocity command (front/rear); correct body-frame transformation, normalizations, action scale and default pose, previous action handling. Preserve source vector mapping and command slew, ±0.675 pure turn in main protocol.
- KEEP_POSE: 62D C03-B, source height and physical-target history; preserve source target slew 5.333333 rad/s and all pose conditions.
- RECOVER_BACK/LEFT/RIGHT: each 135D (three 45D frames), source history initialization/order and absolute action-to-joint-target transform, previous target and safety operations.
- RECOVERY_STABILIZE: 137D, including planar anchor displacement in the correct yaw frame and exact scaling/clipping; capture anchor when source does.

Create portable registry/manifest, model/normalizer hashes, tensor layouts, units, input/output names and shapes, reset/history conventions and per-actor golden test fixtures. Compare browser-generated observations, deterministic actor outputs (same exact inputs), requested targets and applied targets against native Python reference across multiple known/native traced states, including boundary values and transitions. Target max absolute FP32 error ≤1e-5 for normalized actor outputs (justify separately any numerical transformation error; no unexplained difference), observation/target parity at source tolerances. Report each actor separately. Test one-step integrated physics/motor outputs using exact initialization and options as available; do not require long nonlinear contact trajectories to remain bit-exact across numerical platforms.

#### Scheduler
Port or mechanically translate the actual frozen procedural Scheduler from native sim2sim. Preserve every state transition, timeout, command schedule, recovery-case classification, fall debounce, bounded retries, support/settled guards, anchor and previous physical target continuity, pose and WALK success criteria and phase timing. Implement deterministic tick-driven clocks. Scheduler operates on simulation time, never elapsed web wall time. Compare browser FSM with frozen native fixtures (including failure, timeout, retry, fall classification, yaw wrap and turn/drift checks). Assert actual actor selection and action input/output at each transition; record reason. Do not substitute PID, direct recovery, safety bypass, partial hidden teleports, scripted keyframes or other procedural motor behaviors. Do not use native full-episode traces as controller input. A user reset can restore only an explicit initial state for a new episode; no unexpected reset during a primary case.

Freeze browser config, actors/assets, initial states, benchmark panel and stage criteria before actual timed primary runs. Save tests and reports, including any initial failing test and code correction. When defects are fixed, preserve the previous revision and rerun affected tests before numerical evaluation.

### 6. Stage C — browser application

Build a standalone project with a static production bundle (e.g. `web/dist/`), source, lockfile, assets/licenses, instructions and local static serve command. Use relative URLs, no CDN dependency at runtime and no absolute host paths or secrets. Compatible with hosting under a subpath such as /so101-lab/demos/autorobot-v17/. Single-thread WASM fallback must work without cross-origin isolation; additional threaded mode may be tested only if standard static-host compatibility is explicitly documented. Do not depend on COOP/COEP headers unavailable at the intended host unless a qualified fallback exists.

UI should be deliberately simple:
- Scene occupies most of the viewport, showing the actual native Go2 geometry from a close rear-quarter tracking view. Textured/tiled flat floor and fence provide depth and movement cues.
- Case selector (back, left, right) and Start, Pause/Resume, Reset buttons. Reset returns to chosen frozen case and restarts the entire Scheduler; pause is genuine pause of simulation time and physics. The app must report loading, ready, running, paused and terminal success/failure in a small ordinary status area, not obscure the dog or mislabel failures.
- **Video/scene overlay displays only active policy name and simulation time.** Optional performance and diagnostics panel outside the overlay, collapsed by default. No long technical labels over the robot. Do not touch earlier native recordings.
- The corrected camera tracks horizontal averaged heading from the preceding 50 control ticks using continuous causal heading and last-reliable fallback; use world +Z up. Camera eye 2.5 m behind, 1.4 m to side, 1.2 m above; look 0.10 m forward and 0.15 m up, as native camera fix. Use correct rigid transformation if Three.js uses Y-up; no improper reflection or coordinate transform of physics. Audit camera positions above floor for standing, back, left and right states and different yaw headings. Camera and rendering must not modify actual simulation state.
- Optional view controls are acceptable if isolated from physics. Do not introduce user impulses, manual servo overrides or interactive teaching functions in this qualification.

Use live physics snapshots for rendering; interpolate only visually if desired, without feeding interpolated state to control. Decouple visual cadence from simulation ticks. Use requestAnimationFrame for rendering, serial physics/control ticks with no overlapping asynchronous inference. Worker may be used for physics/inference when supported, but not necessary if measured performance is satisfactory. Do not give the renderer ownership of control timing or advance physics merely once per display frame.

Correct real-time pacing: fixed simulation timestep; accumulate elapsed monotonic time, execute each available whole control tick with four substeps; retain accumulator/backlog. Bound catch-up work to keep UI responsive; report inability to keep up rather than dropping/skipping physical ticks, silently clamping away elapsed simulated time, accelerating physics timestep, or hiding overruns. Explicit pause/resume should re-anchor wall timing, not try to simulate paused time. Suspend safely when page hidden and label runs interrupted; do not include hidden-tab throttling in foreground benchmark. Do not use browser virtual time to qualify speed.

### 7. Stage D — closed-loop behavior and real-time benchmark

Use actual installed desktop browser (e.g. Chromium/Chrome) and record version, foreground/visibility status, hardware rendering backend and thread/runtime configuration. Automation is useful if available and allowed, but use an actual visible foreground window for the paced performance panel. Local testing must not require account credentials or changes to browser system settings. If only a headless browser is available, label headless results and do not claim foreground real-time qualification.

Primary case panel (all three), same exact nominal reset states/settling recipes and source Scheduler sequence as V17-SIM2SIM-C01; compare against native MuJoCo, not solely Isaac. Verify actual initial snapshots; distinguish identical nominal starts from fully matched engine state. Recovery -> learned stabilizer -> P4 STAND -> ten original WALK segments (forward, 2 s CW/CCW arcs, backward, strafe right/left, both full 360° in-place turns, front/rear pivots) -> final SIT -> LOW/END. Source protocol controls exact schedule and goals. Do not reorder or shorten one case to conceal failure. No direct comparator or artificial intermediate starts in full cases.

1. Unpaced benchmark without rendering, in browser, execute all three cases or their actual terminal failures if time permits. Measure RTF = simulated seconds / measured wall seconds; per-stage timing; complete tick p50/p95/p99/max and fraction exceeding 20 ms. Exclude initialization and model warmup from steady-state measurements but report them separately. Include scheduler, observations, inference completion, target/motor/forces, all physics substeps, snapshot transfer as appropriate. Do not benchmark just the neural network.
2. Repeat the same frozen panel with live rendering in real-time paced mode (at least one full actual left-origin attempt and attempt all three, including right-origin failure evidence). Run in foreground for each full episode or terminal timeout; no manual pauses during benchmark. At least one full continuous end-to-end success is the engineering target, not a basis for replacing failed starts. Capture all terminal statuses and segment results. If there is no success, still report valid measured closed-loop progress and separate performance qualification from behavioral qualification.
3. At a consistent representative viewport (1280×720 canvas target, report actual drawing buffer, pixel ratio and display refresh), measure FPS, frame duration p50/p95/p99, frame gaps, measured actual control tick intervals, deadline misses, sim/wall drift, backlog peak, final simulation time, steps and substeps count, errors and memory/asset-load size as available. Report renderer cost distinct from physics and actual frame cadence; if available record GPU renderer/device. A 60 FPS animated UI alone is not proof of real-time physics.
4. Verify Start/Pause/Resume/Reset and no server dependency. After local assets have been completely loaded, disconnect the network for an additional real closed-loop run (or use browser offline mode after loading, document exact method), check that no requests/RPC are needed to run it. Static HTTP server may be shut down after loading if all required resources are resident. Record browser Network evidence and any resource reliance. No remote backend physics/inference.
5. Where affordable, isolated native-equivalent stance/WALK/pose/recovery diagnostic fixtures help localize failures; clearly label them. Do not use these as a substitute for the primary panel. No hunting for favorable seeds.

**Performance targets (not a license to weaken physics):**
- Unpaced RTF ≥1.0, preferably ≥1.5 headroom. 
- Paced simulation with rendering: elapsed simulation time within ±1% of active elapsed wall time across a completed ≥30 s episode or terminal interval, excluding startup and explicit pauses, without dropped physics steps. Report results per case.
- Aim for all control ticks computed within 20 ms, report exact fraction over deadline, maximum tick time and paced backlog. Suggested engineering threshold ≥99% full computational ticks ≤20 ms and no sustained growing backlog. If aggregate RTF is fine but deadlines are missed, state both.
- Aim for ≥30 FPS average, with smooth camera and UI responsive; report stalls and low percentile frame rate. Physical ticks remain fixed even if rendering falls behind.
- All six actor and safety-critical Scheduler/actuator/contact checks pass separately before interpreting behavioral outcomes as a valid port.
- Compare all per-skill metrics with native: recovery readiness, support, stabilization, stand, TURN yaw achieved/stalls, travel/pivot drift, SIT/LOW, timeouts, retries and safety incidents. Native strict success 1/3; source Isaac strict success 3/3. Differences under contact dynamics are expected, but unexplained first-step/adapter differences require diagnosis.

Document separate pass/partial/fail decisions for (a) stand-alone browser execution, (b) numerical inference/control port, (c) behavior, (d) real-time performance, (e) static hosting readiness. Do not claim physical robot deployment quality, arbitrary recovery success, performance on other devices or public deployment.

### 8. Deferred recovery/stabilization issue — preserve evidence

Human observed occasional invalid limb configurations causing safety events and unfavorable postures; suspected physical interference between limb segments. This is a hypothesis, not a confirmed cause. Native session.py and model manifest indicate stock v17 self-collisions are disabled via collision masks. Check actual compiled filters and actual observed contact pairs in native/browser model; do not assume limb-on-limb blocking if excluded. Ground/body contacts, proximity to joint limits, motor torque-speed saturation and incompatible learned goals are alternative explanations.

Without changing physical parameters or safety logic, retain useful failure evidence where available: timestamp, active policy, classifier/guard, link/geom contact pairs and actual force, joint positions/velocities, distances to limits, requested/applied targets, saturation, torso orientation and support contacts, anchor drift, retry transitions. Store a short deferred-issues note identifying known failures and suggested future analysis. A subsequent policy refinement campaign may investigate targeted starts and learned recovery/stabilization quality; this campaign shall not retrain or disable/enable self-collisions to improve demo success.

### 9. Deliverables and stopping conditions

Under `web/`:
- Complete local runnable source, build config, lockfile, model exporter, manifests, tests and reproducible static bundle (including runtime dependencies, models and assets); licenses/provenance; README with exact local build/serve/URL instructions, expected loading time, supported browser, limitations, and later static-deployment instructions. No publishing.
- Browser golden tests and benchmark entry points, downloadable/reproducible JSON metrics, actual terminal state visible. All six actors loaded, no fake fallback.

Under `output/V17-WEB-C01/`:
- TASK copy, FINAL_REPORT.md, PROGRESS.md, EXPERIMENT_LOG.md, state.json, resource_ledger.jsonl, RUN_COMMANDS.md, COMPONENT_PROVENANCE.md, REPRODUCIBILITY_AUDIT.md.
- Exact frozen browser manifest including original source hashes, versions and dependency decisions; before/after preservation audit. Parity JSON/tests with numerical errors, physical model audit and contact checks, initial-state verification and Scheduler tests.
- Primary case and per-phase results and actual timing samples, benchmark CSV/JSON, memory/load stats, browser console and relevant network evidence. Summary comparison table with native benchmark and each browser run, explicit execution mode and renderer/device.
- A few clear browser screenshots (at least upright locomotion, recovery, and a terminal state if reached). If browser recording infrastructure is already usable, preferably one uncut actual paced client-side demonstration of the full left-origin sequence, or actual failure as appropriate; recording is secondary to timing tests and must not be used to fake physics or silently change measured workload. Label whether video capture was a separate run. If capture is unavailable, state that rather than spending budget installing unrelated tools.
- STOP reason with remaining budget, accomplished stages, active processes=none, exact path/command for the human to launch the demo, and known limitations. Keep concise main report; detailed diagnostics separate.

Suggested wall-time allocation: 15 min preflight, 45 min export/parity, 30 min app and rendering, 20 min testing, 10 min final audit/report; rebalance within the cap. A slow build or a missing contact/inference function is a legitimate partial result; identify the precise blocker, preserve code, and do not falsely qualify safety or real-time simulation. Stop new work in time to finalize artifacts. Do not begin policy retraining, native correction, Planner training, or public deployment without human review.
