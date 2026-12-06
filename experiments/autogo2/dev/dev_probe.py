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

# get foot link indices
foot_idx={leg: sim.idx[f"{leg}_foot_joint"] for leg in D.LEGS}

def footpos(leg):
    # link frame origin is foot joint origin, at calf end, not sphere center; use link state
    ls=p.getLinkState(sim.rid, foot_idx[leg], computeForwardKinematics=True)
    return ls[0], ls[4]  # world link frame pos, world link frame orientation

# probe slow backward sweep
T=2.0
for i in range(480):
    s=i/479.0
    x = 0.03 - 0.06*s
    qq=D.leg_ik(x, drop)
    targets={leg:[0.0,qq[0],qq[1]] for leg in D.LEGS}
    sim.step(targets,Kp,Kd,eff)
    if i%48==0:
        pos,e,lin=sim.state()
        fp,_=footpos("FL")
        pts=p.getContactPoints(bodyA=sim.rid, bodyB=0, linkIndexA=foot_idx["FL"])
        print(f"i {i} s {s:.2f} base {pos[0]:.4f} {pos[2]:.4f} footFL {fp[0]:.4f} {fp[2]:.4f} ncontacts {len(pts)} qerrFL {targets['FL'][1]-p.getJointState(sim.rid,sim.idx['FL_thigh_joint'])[0]:.3f}")
print("final", sim.state()[0])
p.disconnect()
