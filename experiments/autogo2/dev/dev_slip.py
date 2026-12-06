import math
import pybullet as p
import dev_trot as D

Kp={"hip":1200.,"thigh":1800.,"calf":2400.}
Kd={"hip":30.,"thigh":45.,"calf":60.}
eff={"hip":23.7,"thigh":23.7,"calf":45.43}
sim=D.Sim(0.30)
drop=0.30-D.R_FOOT
q1,q2=D.leg_ik(0.0,drop)
stand={leg:[0.0,q1,q2] for leg in D.LEGS}
for _ in range(480): sim.step(stand,Kp,Kd,eff)
fi={leg:sim.idx[f"{leg}_foot_joint"] for leg in D.LEGS}
stride=0.06;T=0.5;duty=0.6;lift=0.05
phase=0.0
for i in range(240):
    phase=(phase+1/240./T)%1.0
    targets={}; tgtx={}
    for leg,info in D.LEGS.items():
        pl=(phase+(0.5 if info["pair"] else 0))%1.0
        if pl<duty:
            x=0.5*stride-stride*(pl/duty); z=0.0
        else:
            sw=(pl-duty)/(1-duty); sm=0.5*(1-math.cos(math.pi*sw))
            x=-0.5*stride+stride*sm; z=lift*0.5*(1-math.cos(2*math.pi*sw))
        qq=D.leg_ik(x,drop-z); targets[leg]=[0.0,qq[0],qq[1]]; tgtx[leg]=x
    sim.step(targets,Kp,Kd,eff)
    if i%10==0:
        pos=sim.state()[0]
        s=f"i{i} ph{phase:.2f} basex{pos[0]:.4f}"
        for leg in ["FL","FR"]:
            ls=p.getLinkState(sim.rid,fi[leg],computeForwardKinematics=True)
            c=len(p.getContactPoints(bodyA=sim.rid,bodyB=0,linkIndexA=fi[leg]))
            s+=f" {leg} fx{ls[0][0]:.4f} rel{ls[0][0]-pos[0]:.4f} tgt{tgtx[leg]:+.3f} c{c}"
        print(s)
p.disconnect()
