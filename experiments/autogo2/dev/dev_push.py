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
print("before",sim.state()[0])
for i in range(480):
    # force applied to base COM, world frame
    p.applyExternalForce(sim.rid,-1,[100,0,0],[0,0,0],p.WORLD_FRAME)
    sim.step(stand,Kp,Kd,eff)
    if i%80==0:
        pos,e,lin=sim.state()
        print(i,"x",round(pos[0],4),"z",round(pos[2],4),"vx",round(lin[0],3))
p.disconnect()
