#!/usr/bin/env python3
"""Characterise PyBullet TORQUE_CONTROL on one revolute joint.

Fixed base, mass 1 kg, Izz = 0.1 kg m^2, zero gravity, zero damping, no
contact.  Expected angular acceleration alpha = tau / I.

Key result (see artifacts/m2_feasibility/torque_control_test2.txt):

* issuing only TORQUE_CONTROL after ``resetJointState`` is silently
  suppressed (alpha ~ 0), even though the command is accepted;
* issuing ``VELOCITY_CONTROL(targetVelocity=0, force=0)`` once after the
  reset (the conventional Go2 initialization) enables TORQUE_CONTROL:
  measured alpha = 4.99 rad/s^2 for tau/I = 5.0, for both APIs and for
  zero/nonzero initial velocity;
* using force=effort in the velocity-control call brakes the joint (hidden
  velocity servo), so that repair must not be used;
* ``getJointState()[3]`` reports 0 for torque control, so the reported motor
  torque is misleading -- the finite-difference acceleration is the correct
  evidence.
"""

from __future__ import annotations

from pathlib import Path

import pybullet as p

URDF = """<?xml version="1.0"?>
<robot name="single_revolute">
  <link name="base"/>
  <link name="link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.1" ixy="0.0" ixz="0.0" iyy="0.1" iyz="0.0" izz="0.1"/>
    </inertial>
  </link>
  <joint name="joint" type="revolute">
    <parent link="base"/>
    <child link="link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10.0" velocity="20.0"/>
  </joint>
</robot>
"""

DT = 1.0 / 240.0
INERTIA = 0.1
EFFORT = 10.0
NSTEP = 20


def run(api: str, tau: float, qd0: float, init: str) -> tuple[float, float, float]:
    client = p.connect(p.DIRECT)
    p.setTimeStep(DT, physicsClientId=client)
    p.setGravity(0.0, 0.0, 0.0, physicsClientId=client)
    rid = p.loadURDF("/tmp/opencode/sr.urdf", useFixedBase=True,
                     flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=client)
    p.resetJointState(rid, 0, 0.0, qd0, physicsClientId=client)
    if init in ("once", "each", "brake"):
        force = EFFORT if init == "brake" else 0.0
        p.setJointMotorControlArray(rid, [0], p.VELOCITY_CONTROL,
                                    targetVelocities=[0.0], forces=[force],
                                    physicsClientId=client)
    qds = [qd0]
    taus = []
    for _ in range(NSTEP):
        if init == "each":
            p.setJointMotorControlArray(rid, [0], p.VELOCITY_CONTROL,
                                        targetVelocities=[0.0], forces=[0.0],
                                        physicsClientId=client)
        if init == "brake":
            p.setJointMotorControlArray(rid, [0], p.VELOCITY_CONTROL,
                                        targetVelocities=[0.0], forces=[EFFORT],
                                        physicsClientId=client)
        if api == "single":
            p.setJointMotorControl2(rid, 0, p.TORQUE_CONTROL, force=tau,
                                    physicsClientId=client)
        else:
            p.setJointMotorControlArray(rid, [0], p.TORQUE_CONTROL, forces=[tau],
                                        physicsClientId=client)
        p.stepSimulation(physicsClientId=client)
        st = p.getJointState(rid, 0, physicsClientId=client)
        qds.append(float(st[1]))
        taus.append(float(st[3]))
    p.disconnect(physicsClientId=client)
    qdd = [(qds[i + 1] - qds[i]) / DT for i in range(NSTEP)]
    return sum(qdd[2:]) / len(qdd[2:]), qds[-1], sum(taus[2:]) / len(taus[2:])


def main() -> None:
    Path("/tmp/opencode/sr.urdf").write_text(URDF)
    print("single-joint torque characterisation (Izz=0.1, zero gravity/damping)")
    print("case                         alpha_meas  alpha=tau/I  qd_final  tau_reported")
    for api in ("single", "array"):
        for init in ("none", "once", "each", "brake"):
            for qd0 in (0.0, 1.0):
                for tau in (0.0, 0.5, -0.5):
                    a, qdf, tr = run(api, tau, qd0, init)
                    print(f"{api:6s} init={init:5s} qd0={qd0:+.1f} tau={tau:+.1f} "
                          f"{a:+10.4f} {tau / INERTIA:+11.4f} {qdf:+9.4f} {tr:+12.4f}")
    print("\ncoast / hidden-braking check (tau=0, qd0=+1.0):")
    for api in ("single", "array"):
        for init in ("once", "brake"):
            a, qdf, _ = run(api, 0.0, 1.0, init)
            print(f"  {api:6s} init={init:5s} qd_final={qdf:+.6f} alpha={a:+.6f}")


if __name__ == "__main__":
    main()
