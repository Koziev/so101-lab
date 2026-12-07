#!/usr/bin/env python3
"""Reproduce the trusted torque-interface defect (M2-WBC blocker).

The plant disables the default motors at startup with
``VELOCITY_CONTROL, forces=0``.  PyBullet keeps that zero as the joint motor
force limit, so a later ``TORQUE_CONTROL`` command applies 0 N.m until the
limit is restored.  This script demonstrates the defect and the minimal fix in
a separate PyBullet DIRECT client (not the measured simulation).
"""

from __future__ import annotations

import pybullet as p
import pybullet_data

URDF = "/home/inkoziev/github/unitree_ros/robots/h2_description/H2.urdf"


def main() -> None:
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1 / 240)
    rid = p.loadURDF(URDF, basePosition=[0, 0, 1.05], useFixedBase=False,
                     flags=p.URDF_USE_INERTIA_FROM_FILE)
    mov = [i for i in range(p.getNumJoints(rid)) if p.getJointInfo(rid, i)[2] != p.JOINT_FIXED]
    j = 6

    print("Case A: plant init VELOCITY_CONTROL forces=0, then TORQUE_CONTROL 5 N.m")
    p.setJointMotorControlArray(rid, mov, p.VELOCITY_CONTROL, forces=[0.0] * len(mov))
    for k in range(3):
        p.setJointMotorControlArray(rid, mov, p.TORQUE_CONTROL,
                                    forces=[0.0 if i != j else 5.0 for i in mov])
        p.stepSimulation()
        st = p.getJointState(rid, j)
        print(f"  step {k}: tau_applied={st[3]:+.4f} N.m  qd={st[1]:+.4f}")

    print("Case B: restore motor force limit, then TORQUE_CONTROL 5 N.m")
    p.setJointMotorControlArray(rid, mov, p.VELOCITY_CONTROL, forces=[500.0] * len(mov))
    for k in range(3):
        p.setJointMotorControlArray(rid, mov, p.TORQUE_CONTROL,
                                    forces=[0.0 if i != j else 5.0 for i in mov])
        p.stepSimulation()
        st = p.getJointState(rid, j)
        print(f"  step {k}: tau_applied={st[3]:+.4f} N.m  qd={st[1]:+.4f}")

    p.disconnect()


if __name__ == "__main__":
    main()
