import math
import pybullet as p
import dev_trot as D

def test(force, motors, label):
    Kp={"hip":60.,"thigh":80.,"calf":100.}
    Kd={"hip":1.5,"thigh":2.0,"calf":2.5}
    eff={"hip":23.7,"thigh":23.7,"calf":45.43}
    sim=D.Sim(0.30)
    drop=0.30-D.R_FOOT
    q1,q2=D.leg_ik(0.0,drop)
    stand={leg:[0.0,q1,q2] for leg in D.LEGS}
    for _ in range(480): sim.step(stand,Kp,Kd,eff)
    p0=sim.state()[0]
    for i in range(480):
        if motors:
            for leg in D.LEGS:
                for n,qdes in zip(D.JNAMES[leg],stand[leg]):
                    j=sim.idx[n]; js=p.getJointState(sim.rid,j); kind=n.split('_')[1]
                    tau=Kp[kind]*(qdes-js[0])-Kd[kind]*js[1]
                    tau=max(-eff[kind],min(eff[kind],tau))
                    p.setJointMotorControl2(sim.rid,j,p.TORQUE_CONTROL,force=tau)
        p.applyExternalForce(sim.rid,-1,[force,0,0],[0,0,0],p.WORLD_FRAME)
        p.stepSimulation()
    pos,e,lin=sim.state()
    print(label,"dx",round(pos[0]-p0[0],4),"dz",round(pos[2]-p0[2],4),"vx",round(lin[0],3),"rpy",[round(math.degrees(v),1) for v in e])
    p.disconnect()

for f in [100,1000,5000]:
    test(f, True, f"force{f}_motors")
test(1000, False, "force1000_nomotors")
