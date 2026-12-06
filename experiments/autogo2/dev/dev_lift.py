import math
import pybullet as p
import dev_trot as D

def run(kp, kd, lift):
    Kp={"hip":kp*0.75,"thigh":kp,"calf":kp*1.3}
    Kd={"hip":kd*0.75,"thigh":kd,"calf":kd*1.3}
    eff={"hip":23.7,"thigh":23.7,"calf":45.43}
    sim=D.Sim(0.30)
    drop=0.30-D.R_FOOT
    q1,q2=D.leg_ik(0.0,drop)
    stand={leg:[0.0,q1,q2] for leg in D.LEGS}
    for _ in range(480): sim.step(stand,Kp,Kd,eff)
    fi=sim.idx["FL_foot_joint"]
    print("=== kp",kp,"kd",kd,"lift",lift)
    for i in range(240):
        frac=min(1.0,i/120.0)
        qq=D.leg_ik(0.0, drop-lift*frac)
        targets={leg:[0.0,q1,q2] for leg in D.LEGS}
        targets["FL"]=[0.0,qq[0],qq[1]]
        sim.step(targets,Kp,Kd,eff)
        if i%20==0:
            pos=sim.state()[0]
            ls=p.getLinkState(sim.rid,fi,computeForwardKinematics=True)
            c=len(p.getContactPoints(bodyA=sim.rid,bodyB=0,linkIndexA=fi))
            jt=sim.idx["FL_thigh_joint"]; jc=sim.idx["FL_calf_joint"]
            jst=p.getJointState(sim.rid,jt); jsc=p.getJointState(sim.rid,jc)
            print(f"i{i} footz {ls[0][2]-pos[2]:.3f} c{c} q1 {jst[0]:.3f}->{qq[0]:.3f} tau_thigh_meas {jst[3]:.2f} q2 {jsc[0]:.3f}->{qq[1]:.3f} tau_calf_meas {jsc[3]:.2f}")
    p.disconnect()

for kp,kd in [(80,2),(300,8),(800,20)]:
    run(kp,kd,0.08)
