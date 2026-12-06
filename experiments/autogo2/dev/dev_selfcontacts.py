import math
import pybullet as p
import dev_trot as D

Kp={"hip":60.,"thigh":80.,"calf":100.}
Kd={"hip":1.5,"thigh":2.0,"calf":2.5}
eff={"hip":23.7,"thigh":23.7,"calf":45.43}
sim=D.Sim(0.30)
drop=0.30-D.R_FOOT
q1,q2=D.leg_ik(0.0,drop)
stand={leg:[0.0,q1,q2] for leg in D.LEGS}
for _ in range(480): sim.step(stand,Kp,Kd,eff)
sc=p.getContactPoints(bodyA=sim.rid, bodyB=sim.rid)
print("self contacts", len(sc))
for c in sc[:50]:
    print("A",c[3],p.getJointInfo(sim.rid,c[3])[1].decode(),"B",c[4],p.getJointInfo(sim.rid,c[4])[1].decode(),"pos",[round(v,3) for v in c[5]],"dist",round(c[8],5),"nF",round(c[9],2))
p.disconnect()
