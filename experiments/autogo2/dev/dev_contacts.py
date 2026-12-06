import math, time
import pybullet as p
import dev_trot as D

sim = D.Sim(0.30)
Kp={"hip":60.,"thigh":80.,"calf":100.}
Kd={"hip":1.5,"thigh":2.0,"calf":2.5}
eff={"hip":23.7,"thigh":23.7,"calf":45.43}
drop=0.30-D.R_FOOT
q1,q2=D.leg_ik(0.0,drop)
stand={leg:[0.0,q1,q2] for leg in D.LEGS}
for _ in range(480):
    sim.step(stand,Kp,Kd,eff)
print("base", sim.state()[0])
for i in range(p.getNumJoints(sim.rid)):
    ji=p.getJointInfo(sim.rid,i)
    if ji[2] in (p.JOINT_FIXED,p.JOINT_REVOLUTE):
        ls=p.getLinkState(sim.rid,i,computeForwardKinematics=True)
        print(i, ji[1].decode(), "z", round(ls[0][2],4), "x",round(ls[0][0],3), "y",round(ls[0][1],3), "mass", p.getDynamicsInfo(sim.rid,i)[0])
print("contacts:")
for c in p.getContactPoints(bodyA=sim.rid):
    print("link", c[3], p.getJointInfo(sim.rid,c[3])[1].decode(), "pos", [round(v,4) for v in c[5]], "normal", [round(v,3) for v in c[7]], "dist", round(c[8],5), "normalForce", round(c[9],2), "friction", c[10], c[11])
p.disconnect()
