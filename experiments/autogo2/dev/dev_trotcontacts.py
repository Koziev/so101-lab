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
foot_idx={leg: sim.idx[f"{leg}_foot_joint"] for leg in D.LEGS}
stride=0.06; T=0.5; duty=0.6; lift=0.05
phase=0.0
for i in range(480):
    phase=(phase+1/240./T)%1.0
    targets={}
    tgtz={}
    for leg,info in D.LEGS.items():
        offset=0.5 if info["pair"] else 0.0
        pl=(phase+offset)%1.0
        if pl<duty:
            x=0.5*stride-stride*(pl/duty); z=0.0
        else:
            sw=(pl-duty)/(1-duty); sm=0.5*(1-math.cos(math.pi*sw))
            x=-0.5*stride+stride*sm; z=lift*0.5*(1-math.cos(2*math.pi*sw))
        qq=D.leg_ik(x, drop-z)
        targets[leg]=[0.0,qq[0],qq[1]]; tgtz[leg]=z
    sim.step(targets,Kp,Kd,eff)
    if i%20==0:
        pos=sim.state()[0]
        s=""
        for leg in D.LEGS:
            ls=p.getLinkState(sim.rid,foot_idx[leg],computeForwardKinematics=True)
            contacts=len(p.getContactPoints(bodyA=sim.rid,bodyB=0,linkIndexA=foot_idx[leg]))
            s+=f" {leg} z{ls[0][2]-pos[2]:.3f} tgt{tgtz[leg]:.3f} c{contacts}"
        print(f"i{i} phase{phase:.2f} base x{pos[0]:.3f}"+s)
p.disconnect()
