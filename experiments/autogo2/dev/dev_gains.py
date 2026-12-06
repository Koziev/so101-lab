import math, sys
import pybullet as p
import dev_trot as D

def run(Kp,Kd,eff,label):
    sim = D.Sim(0.30)
    drop=0.30-D.R_FOOT
    q1,q2=D.leg_ik(0.0,drop)
    stand={leg:[0.0,q1,q2] for leg in D.LEGS}
    for _ in range(480):
        sim.step(stand,Kp,Kd,eff)
    pos0,e0,_=sim.state()
    # sweep all feet backward 0.06 over 1s, hold
    for i in range(360):
        s=min(1.0,i/240.0)
        x=0.03-0.06*s
        qq=D.leg_ik(x, drop)
        targets={leg:[0.0,qq[0],qq[1]] for leg in D.LEGS}
        sim.step(targets,Kp,Kd,eff)
    pos,e,lin=sim.state()
    # actual foot x relative base frame
    ls=p.getLinkState(sim.rid, sim.idx["FL_foot_joint"], computeForwardKinematics=True)
    print(label, "base dx", round(pos[0]-pos0[0],4), "dz", round(pos[2]-pos0[2],4), "footx", round(ls[0][0]-pos[0],4), "rpy", [round(math.degrees(v),2) for v in e])
    p.disconnect()

if __name__=="__main__":
    for kp, kd in [(60,1.5),(150,4),(300,8),(600,15),(1000,25)]:
        Kp={"hip":kp*0.75,"thigh":kp,"calf":kp*1.3}
        Kd={"hip":kd*0.75,"thigh":kd,"calf":kd*1.3}
        eff={"hip":23.7,"thigh":23.7,"calf":45.43}
        run(Kp,Kd,eff,f"Kp{kp}")
