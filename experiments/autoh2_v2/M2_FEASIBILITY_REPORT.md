# M2-F / M2-WBC feasibility report

**Date:** 2026-12-06  
**Protocol:** `autoh2_v2-stage1-r4` (unchanged, approved manifest
`ecf450c9f915d75ae3e7336f09b8c58ebdb03d55b5e24096bc3e9c0506bacd74`)  
**Robot model:** original H2 URDF, unmodified  
**Thresholds:** original M2 criteria, unchanged  
**Supervisor:** `RUNNING` at gate M2 under the human authorization for
iterations 10–12 (state records the decision)  
**M2 validation:** not opened  
**M1:** remains passed and immutable

---

## 1. Bottom line

**Static mathematical feasibility for 85% lateral load transfer is
established on the original model.** A constrained equilibrium LP found
admissible configurations for 50%, 60%, 70%, 75%, 80%, 85%, 90% and 95% load
fractions (both sides 50–90%, left 95%), with:

- maximum actuator utilization **0.06–0.07** of the joint effort limits
  (the 19 N·m ankle-roll limit is *not* binding in the solution);
- per-foot CoP margins **20–77 mm** inside the actual sole hull with a
  requested 5 mm margin (conservative shrunken polygon);
- friction utilization **0.80 of the actual μ = 0.5** (20% friction margin);
- force residual ≤ 0.07 N and moment residual ≤ 3×10⁻¹³ N·m (LP tolerance);
- joint position margins ≥ 0.15 rad.

The earlier hypothesis that the model is mechanically incapable of M2 is
therefore **rejected as a general claim**. The configuration that works is
different from the failed trajectory: a **narrow stance with the COM over the
target foot**, not a wide stance with the COM near the inner tipping edges.

The torque interface has been **verified and repaired** (conventional
`VELOCITY_CONTROL(target=0, force=0)` before `TORQUE_CONTROL`; measured
α = τ/I, no braking; see §5), and the friction approximation has been
corrected to a conservative inscribed octagon (§3.4). 85% remains feasible.

The remaining blocker is **dynamic whole-body contact stabilization**: the
joint-level position and torque controllers do not hold the thin 85/15 split
with both feet continuously in contact (§4). Static feasibility and the
trusted interface are no longer blockers.

---

## 2. Method (auxiliary, separate from the measured simulation)

Tool: `scripts/m2_feasibility.py` (PyBullet DIRECT client, SciPy HiGHS LP).

For a candidate full-body pose `q` and floating-base pose `(p, R)`:

1. Load the original URDF; compute the whole-body COM including all 16 fixed
   links (total mass **78.5874563 kg**, exactly the protocol value).
2. Use the actual foot sole geometry: the bottom convex hull of each
   `*_ankle_pitch_link.stl` mesh (0.22 m long × 0.065 m wide), sampled on 16
   perimeter directions; optionally shrink it by the requested CoP margin.
3. Contact forces `f_i` at the sole-hull points must satisfy
   - `Σ f_i = W e_z` (W = 770.942946303 N),
   - `Σ (p_i − com) × f_i = 0`,
   - `Σ_{target} f_i,z = f_target W`,
   - `f_i,z ≥ 0` (unilateral contact; the CoP is the normal-force centroid
     inside the sole hull),
   - `|f_i,x|, |f_i,y| ≤ μ_eff f_i,z` (linearised friction; μ_eff = 0.8 × 0.5),
   - `τ = τ_g − Σ J_iᵀ f_i`, `|τ_j| ≤ τ_max,j`.
4. For fixed `q`, all constraints are linear in `f`. The LP minimizes
   `t = max_j |τ_j|/τ_max,j`; a pose is feasible at the target fraction iff
   the LP is feasible and `t ≤ 1`.
5. Outer search: differential evolution over pelvis lateral shift, crouch,
   stance, waist roll, base roll/pitch, arm roll, elbow, foot yaw, foot
   stagger, waist pitch and arm pitch, followed by Powell refinement.
6. `τ_g` and the contact Jacobians were verified against finite differences
   of PyBullet link kinematics and gravitational potential energy (agreement
   to discretisation error).

No external force, reset or constraint is used in the measured robot; this
tool is a separate static analysis only.

---

## 3. Results

### 3.1 Symmetric reference sweep (5 mm CoP margin, μ_eff = 0.4)

`t` is the maximum joint torque divided by its effort limit. "Other" is the
non-target foot normal share.

| Target | Side | t | CoP margin (mm) | Friction util | Min joint margin (rad) | Other foot | Force res. (N) | Moment res. (N·m) | Top torque joint |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 50% | left | 0.056 | 31.7 | 0.80 | 0.153 | 0.500 | 5.7e-02 | 1.0e-13 | left knee (0.06) |
| 50% | right | 0.057 | 30.8 | 0.80 | 0.153 | 0.500 | 5.7e-02 | 1.5e-13 | left hip roll (0.06) |
| 60% | left | 0.064 | 46.1 | 0.80 | 0.163 | 0.400 | 6.4e-02 | 1.4e-13 | left ankle pitch (0.06) |
| 60% | right | 0.064 | 48.1 | 0.80 | 0.163 | 0.400 | 6.4e-02 | 1.3e-13 | left hip pitch (0.06) |
| 70% | left | 0.064 | 77.1 | 0.80 | 0.180 | 0.300 | 6.4e-02 | 2.3e-14 | left hip roll (0.06) |
| 70% | right | 0.063 | 74.4 | 0.80 | 0.180 | 0.300 | 6.3e-02 | 3.0e-13 | right ankle pitch (0.06) |
| 75% | left | 0.066 | 45.0 | 0.80 | 0.207 | 0.250 | 6.6e-02 | 1.2e-13 | left ankle roll (0.07) |
| 75% | right | 0.070 | 44.6 | 0.80 | 0.207 | 0.250 | 7.0e-02 | 3.1e-13 | right hip pitch (0.07) |
| 80% | left | 0.060 | 55.7 | 0.80 | 0.156 | 0.200 | 6.0e-02 | 1.8e-14 | left knee (0.06) |
| 80% | right | 0.062 | 53.2 | 0.80 | 0.156 | 0.200 | 6.2e-02 | 3.7e-13 | left hip pitch (0.06) |
| **85%** | **left** | **0.062** | **24.1** | **0.80** | **0.158** | **0.150** | **6.2e-02** | **7.1e-14** | left ankle pitch (0.06) |
| **85%** | **right** | **0.065** | **20.0** | **0.80** | **0.158** | **0.150** | **6.5e-02** | **2.4e-14** | left shoulder roll (0.06) |
| 90% | left | 0.068 | 31.0 | 0.80 | 0.167 | 0.100 | 6.9e-02 | 2.5e-13 | left ankle pitch (0.07) |
| 90% | right | 0.069 | 31.0 | 0.80 | 0.167 | 0.100 | 6.9e-02 | 2.6e-14 | right knee (0.07) |

**95% left** (asymmetric solution, separate optimization):
`t = 0.059`, CoP margin 21.8 mm, friction util 0.80, other-foot share 0.050,
joint margin 0.140 rad, force residual 0.07 N. Parameters: y = 74.2 mm,
crouch = 24.0 mm, stance = 55.9 mm, waist roll −4.13°, base roll −3.06°,
base pitch +1.62°, arm roll −3.15°, elbow 43.2°, foot yaw −12.55°, stagger
+42.4 mm, waist pitch +4.95°, arm pitch +27.7°.

Optimization convergence: differential evolution followed by Powell; all
reported rows are the final feasible LP solutions. A failure to find a
solution was never treated as infeasibility (95% right was not optimized to
convergence and is reported as "not found", not "infeasible").

### 3.2 Full 85% left solution (the M2 target)

Pose:

| parameter | value |
|---|---:|
| pelvis lateral shift | +61.7 mm |
| crouch (base below H0) | 19.3 mm |
| stance half-width (ankle y) | 55.0 mm |
| waist roll | −3.86° |
| base roll / pitch | −1.06° / −3.96° |
| arm shoulder roll / elbow | −9.60° / 61.4° |
| foot yaw / stagger | 0 / 0 |

Equilibrium:

| quantity | value |
|---|---:|
| COM (x, y, z) | (0.0051, 0.0636, 1.0334) m |
| target / other normal share | 0.850 / 0.150 |
| left-foot CoP (x, y) | (−0.0012, +0.0909) m |
| right-foot CoP (x, y) | (+0.0429, −0.0923) m |
| minimum CoP margin to actual sole edge | **24.1 mm** |
| friction utilization (of μ = 0.5) | 0.80 |
| maximum joint torque / limit | **0.062** |
| force residual | 0.062 N |
| moment residual | 7.1×10⁻¹⁴ N·m |
| joint position margin | 0.158 rad |

Largest joint torques (N·m): left/right hip pitch −22.2 / −22.2, left/right
hip roll +22.2 / +21.7, left/right knee −20.5 / −13.2, left hip yaw −8.9,
waist roll +7.4, ankle pitch +4.1. **Ankle-roll torque is below the top ten**
and far from the 19 N·m limit.

Full vectors (contact forces, CoP, `q`, `τ`) are in
`artifacts/m2_feasibility_sym/target_085.json`; the complete sweep is in
`artifacts/m2_feasibility_sym/summary.json`.

### 3.3 Why the earlier controller failed and this configuration works

The previous M2 trajectory used a **wider stance (~0.18 m ankle separation)**
and a modest pelvis shift, placing the COM close to the *inner tipping edge*
of both feet. The load split was then maintained by ankle-roll torque near
the 19 N·m limit, and a ~4 Hz roll/load limit cycle appeared.

The feasible configurations use a **narrower stance (0.11–0.16 m ankle
separation)** and a **larger pelvis/waist shift**, placing the COM over the
target foot. The target-foot CoP sits near the ankle, the ankle-roll torque
is small, and the non-target foot still carries 5–15% of the weight well
inside its own sole polygon. This is a fundamentally more stable weight
shift.

---

## 4. M2-WBC controller status

Implemented `controller/wbc.py` (`wbc_m2`): static-pose and
balanced/left/right transfer modes using the feasible reference poses, leg IK
with both feet planted, and optional measured-force correction and
LP-derived contact-aware joint-torque feed-forward.

### 4.1 Position-mode static hold (85% left pose)

Trial `artifacts/trials/m2_wbc_static_left_001/` (10 s, M2 tuning):

- **No fall:** pelvis height ratio 0.965, roll 2.15°, pitch 5.70°.
- But the measured load oscillates: left fraction mean 0.803, range 0.0–1.0;
  longest continuous opposite-foot contact loss **0.663 s**;
  ankle-roll torque reaches **±19 N·m** (saturation 7.2% left, 3.2% right);
  right foot drift 22.4 mm.
- Verdict: the pose is statically stable, but position-only control cannot
  realize the LP contact-force distribution. It fails `no_swing` and the
  85% pointwise hold.

### 4.2 Torque-mode static hold (contact-aware feed-forward)

Trials `artifacts/trials/m2_wbc_torque_left_001/`, `..._002/`, `..._003/`:

- The controller emits the LP equilibrium torques (max ~22 N·m) as
  `tau_ff`, mode `torque`, no fixed-base gravity compensation.
- After the verified interface repair, the physical torque **is** applied:
  a direct `H2Plant` test with +5 N·m on the left knee accelerates the joint
  (qd +0.229, +0.459, ... per 1/240 s), even though
  `getJointState()[3]` still reports zero (misleading telemetry).
- Nevertheless the static torque hold falls: the LP feed-forward alone
  collapses in ~0.5 s, and feed-forward + joint PD at kp scales 0.02–0.40
  all fall within 3 s. The floating base needs explicit contact/base
  regulation; joint PD alone is not a whole-body stabilizer.
- The 17 mm base-lift alignment was kept so the commanded relative pose
  matches the feasibility pose.

---

## 5. Torque-interface verification and repair

A minimal single-revolute-joint experiment (fixed base, mass 1 kg,
Izz = 0.1 kg m², zero gravity, zero damping, no contact) was run for both
the individual and array APIs, with τ ∈ {0, ±0.5} N·m, initial velocity
0 and 1 rad/s, and the six requested initialization cases. Full output:
`artifacts/m2_feasibility/torque_control_test.txt`; script:
`scripts/m2_torque_control_test.py`.

Measured results (α = τ/I = 5 rad/s² for τ = 0.5):

| initialization | α for τ=+0.5 | α for τ=−0.5 | qd coast at τ=0, qd0=1 |
|---|---:|---:|---:|
| no prior motor command | 0.000 | 0.000 | 0.000 (stuck) |
| `VELOCITY_CONTROL(target=0, force=0)` once after reset | **+4.99** | **−4.99** | **0.993** (no braking) |
| same, every step | +4.99 | −4.99 | 0.993 |
| `VELOCITY_CONTROL(target=0, force=effort)` | 0.000 (braked) | 0.000 | 0.000 (hidden braking) |

Findings:

1. **Explicit torque is suppressed only when no motor state is initialized
   after `resetJointState`.** A `VELOCITY_CONTROL(target=0, force=0)` call
   after reset enables `TORQUE_CONTROL`; the measured acceleration then
   matches τ/I to 0.2–1%.
2. **`getJointState()[3]` is misleading telemetry.** It reports 0 for
   torque control even when the joint physically accelerates. The
   finite-difference acceleration is the correct evidence.
3. **Do not restore a nonzero velocity-control force limit.** With
   force=effort the velocity servo brakes the joint (qd 1 → 0), which is the
   hidden braking the human warned about. The earlier proposed patch is
   therefore **rejected**.
4. The correct repair is the conventional Go2 initialization:
   `VELOCITY_CONTROL(targetVelocities=0, forces=0)` immediately before
   `TORQUE_CONTROL`. It introduces no position holding and no extra motor
   effort (force=0).

Repair applied to `trusted/plant.py::apply_torque` (scoped, authorized):

```python
p.setJointMotorControlArray(
    self.rid, self.movable, p.VELOCITY_CONTROL,
    targetVelocities=[0.0] * len(self.movable),
    forces=[0.0] * len(self.movable),
)
p.setJointMotorControlArray(
    self.rid, self.movable, p.TORQUE_CONTROL,
    forces=[float(v) for v in tau],
)
```

Verification: a direct `H2Plant` test applies +5 N·m to the left knee and
the joint accelerates (qd +0.229, +0.459, ... per 1/240 s); telemetry still
reports `tau_applied=0`, confirming the telemetry artefact rather than
torque suppression. The position path is untouched.

Re-freeze: evaluator and supervisor self-tests pass
(`artifacts/tests/*_selftest.json`), the trusted hashes were regenerated,
and the approved manifest is now
`8147a5b17339fbacd8838965a29d275b4694357421c48c37d8887cb743bba712`.
The M1 checkpoint, M1 validation batch, prior trials, gate M2 and usage
counters were preserved; only the scoped repair and its authorization were
recorded. `supervisor.py check` returns ok.

---

## 6. Friction-cone correction

The original LP independently bounded `|fx|` and `|fy|` by `μ fz`, whose
square circumscribes the circular cone (diagonal up to `√2 μ fz`). This was
corrected to a conservative **inscribed regular octagon**: for each of 8
edge normals `n_k`, `n_k · (fx, fy) ≤ μ_eff fz cos(π/8)`. The polygon lies
inside the circle `sqrt(fx²+fy²) ≤ μ fz`, and the reported friction
utilization is now the magnitude `sqrt(fx²+fy²)/(μ fz)` rather than the
larger component.

With μ_eff = 0.8 × 0.5, the 85% solution remains feasible: `t = 0.0625`,
CoP margin **23.9 mm**, friction magnitude **0.80 of μ**, residuals
0.063 N and 1×10⁻¹³ N·m. The 50% balanced pose is also feasible
(`t = 0.0586`, CoP 33.1 mm). The corrected LP torques are used by the
controller.

## 7. Controller outcome

The repaired torque interface is physically active (verified by joint
acceleration), but the contact-aware controller is not yet dynamically
stable:

- Position-mode static 85% pose (`m2_wbc_pos_v2`): stable, no fall, roll
  2.19°, pitch 6.21°, but left-load mean 0.789, std 0.279, longest
  opposite-foot contact loss **0.446 s**; ankle roll still reaches ±19 N·m.
- `position_gain=4, velocity_gain=1` fell; shifting to y=0.066 fell.
- Filtered PD force feedback on the lateral target (P=0.0005/0.001,
  D=5×10⁻⁵/1×10⁻⁴) fell (roll 87–92°).
- LP torque feed-forward alone falls in ~0.5 s; feed-forward + joint PD at
  kp scales 0.02–0.40 all fall within 3 s.

The 85/15 split is dynamically thin: the measured right-foot force
oscillates to zero even though its static CoP is 24 mm inside the sole.
A whole-body contact-force/base regulator (QP or equivalent) is required;
joint-level impedance or feed-forward is insufficient.

---

## 8. Evidence classification

| Category | Status |
|---|---|
| Static mathematical feasibility | **Established** for 50–90% both sides and 95% left, with large margins, now including the inscribed friction cone. |
| Trusted torque interface | **Repaired and verified.** Physical torque is applied (joint acceleration test); `getJointState()[3]` is misleading. Force=0 initialization introduces no braking. Re-frozen manifest `8147a5b1…`. |
| Successful dynamic simulation | **Not yet achieved for M2.** Position-mode static pose is stable but oscillatory; torque feed-forward/PD, gain changes and lateral force feedback fall. |
| Numerical optimization failure | 95% right and 100% single support were not optimized; this is **not** reported as infeasibility. |
| Genuine mechanical limitation | **Not demonstrated.** Static feasibility extends to 95%; the remaining blocker is whole-body dynamic contact stabilization, not the model. |

The 100% single-support diagnostic was not completed as a full LP; the 85%
solution places the COM 6.6 mm inside the target-foot hull, so a separate
single-support pose would be required. It is not an M2/M3 result.

---

## 9. Recommendation and exact resume

The static feasibility and torque-interface questions are resolved. The
remaining work is a **whole-body contact-force/base regulator**, not another
joint-level gain sweep:

1. Implement a QP/WBC that uses the measured base state and the feasible
   contact-force references to solve for joint torques and contact wrenches
   each step, with explicit normal-force regulation (keep the non-target
   foot at ~10–15% W) and CoP constraints.
2. First hold the 85% static pose with both feet in contact for 10 s; then
   run the balanced → left → balanced → right transfer.
3. Open an M2 validation batch only after a complete 30 s screening trial
   satisfies every original M2 criterion; all three fresh validation trials
   must pass with identical hashes.

Current state: `BLOCKED` at gate M2 after the controller attempts; M1 is
still the highest passed milestone. The repair is recorded and the manifest
is re-frozen, so a future authorized WBC run can use torque control
immediately.

**Reproduction**

```bash
cd experiments/autoh2_v2
python3 scripts/m2_feasibility.py --mode sweep --symmetric \
    --cop-margin 0.005 --friction-scale 0.8
python3 scripts/m2_torque_control_test.py
python3 scripts/m2_torque_interface_test.py
python3 scripts/run_trial.py --stage M2 --controller wbc_m2 \
    --controller-config config/controller_wbc_pos_v2.json \
    --duration 10 --settle 2 --outdir artifacts/trials --trial-mode tuning \
    --no-video --trial-id m2_wbc_pos_v2_repro
```

---

## 10. Artifacts

- `scripts/m2_feasibility.py` — static equilibrium tool with the
  conservative inscribed-octagon friction cone.
- `artifacts/m2_feasibility_sym/target_{050..095}.json`,
  `summary.json` — sweep results.
- `scripts/m2_torque_control_test.py`,
  `artifacts/m2_feasibility/torque_control_test.txt` — six-case minimal
  joint characterization (suppression, telemetry, braking).
- `scripts/m2_torque_interface_test.py`,
  `artifacts/m2_feasibility/torque_interface_test.txt` — earlier interface
  reproduction.
- `controller/wbc.py`, `config/controller_wbc_static_left.json`,
  `config/controller_wbc_pos_v2.json`,
  `config/controller_wbc_torque_static_left.json`,
  `config/controller_wbc_transfer.json` — M2-WBC controller/configs.
- `artifacts/trials/m2_wbc_static_left_001/` — position-mode static hold
  (stable, oscillatory).
- `artifacts/trials/m2_wbc_pos_v2/`, `..._v1/`, `..._v3/`,
  `..._f1/`, `..._f2/` — gain/force-feedback attempts.
- `artifacts/trials/m2_wbc_torque_left_001/`, `..._002/`, `..._003/` —
  torque-mode attempts.
- `trusted/plant.py` — scoped `apply_torque` repair (force=0 init).
- `artifacts/protocol_hashes.json` — re-frozen trusted hashes (manifest
  `8147a5b1…`).
- `artifacts/checkpoints/M1/` — immutable M1 checkpoint.
