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
for _ in range(480):
    sim.step(stand,Kp,Kd,eff)
pos0=sim.state()[0]
j=sim.idx["FL_thigh_joint"]
for i in range(300):
    s=min(1.0,i/240.0)
    x=0.03-0.06*s
    qq=D.leg_ik(x,drop)
    targets={leg:[0.0,qq[0],qq[1]] for leg in D.LEGS}
    sim.step(targets,Kp,Kd,eff)
    if i%30==0:
        js=p.getJointState(sim.rid,j)
        pos=sim.state()[0]
        print(f"i{i} s{s:.2f} tgt {qq[0]:.3f} meas {js[0]:.3f} qd {js[1]:.3f} applied {js[3]:.2f} base dx {pos[0]-pos0[0]:.4f}")
p.disconnect()
