import math
import pybullet as p
import dev_trot as D

Kp={"hip":300.,"thigh":300.,"calf":390.}
Kd={"hip":8.,"thigh":8.,"calf":10.4}
eff={"hip":23.7,"thigh":23.7,"calf":45.43}
sim=D.Sim(0.30)
drop=0.30-D.R_FOOT
q1,q2=D.leg_ik(0.0,drop)
stand={leg:[0.0,q1,q2] for leg in D.LEGS}
for _ in range(480): sim.step(stand,Kp,Kd,eff)
for i in range(240):
    frac=min(1.0,i/120.0)
    qq=D.leg_ik(0.0, drop-0.08*frac)
    targets={leg:[0.0,q1,q2] for leg in D.LEGS}
    targets["FL"]=[0.0,qq[0],qq[1]]
    sim.step(targets,Kp,Kd,eff)
print("base",sim.state()[0])
for i in range(p.getNumJoints(sim.rid)):
    if p.getJointInfo(sim.rid,i)[2] in (p.JOINT_FIXED,p.JOINT_REVOLUTE):
        ls=p.getLinkState(sim.rid,i,computeForwardKinematics=True)
        print(i,p.getJointInfo(sim.rid,i)[1].decode(),"z",round(ls[0][2],4),"x",round(ls[0][0],3),"y",round(ls[0][1],3))
print("contacts:")
for c in p.getContactPoints(bodyA=sim.rid):
    print("link",c[3],p.getJointInfo(sim.rid,c[3])[1].decode(),"pos",[round(v,4) for v in c[5]],"normal",[round(v,3) for v in c[7]],"nF",round(c[9],2))
p.disconnect()
