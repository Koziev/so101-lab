import math
import pybullet as p
import pybullet_data

L=0.213; R=0.022
LEGS=["FL","FR","RL","RR"]
JN={leg:[f"{leg}_hip_joint",f"{leg}_thigh_joint",f"{leg}_calf_joint"] for leg in LEGS}
def ik(x,drop):
    r2=x*x+drop*drop
    c=max(-1,min(1,(r2-2*L*L)/(2*L*L)))
    a2=math.acos(c); beta=math.atan2(L*math.sin(a2),L+L*math.cos(a2)); phi=math.atan2(x,drop); a1=phi-beta
    return -a1,-a2

p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")
p.setAdditionalSearchPath("/home/inkoziev/github/unitree_ros/robots")
p.setGravity(0,0,-9.81)
p.setPhysicsEngineParameter(fixedTimeStep=1/240.,numSolverIterations=50,numSubSteps=1)
rid=p.loadURDF("go2_description/urdf/go2_description.urdf",basePosition=[0,0,1.0],useFixedBase=True)
idx={p.getJointInfo(rid,i)[1].decode():i for i in range(p.getNumJoints(rid))}
q1,q2=ik(0.0,0.278)
# set stand pose
for leg in LEGS:
    for n,q in zip(JN[leg],[0,q1,q2]):
        p.resetJointState(rid,idx[n],q,0.0)
Kp={"hip":300.,"thigh":300.,"calf":390.}
Kd={"hip":8.,"thigh":8.,"calf":10.4}
eff={"hip":23.7,"thigh":23.7,"calf":45.43}
for i in range(240):
    frac=min(1.0,i/120.0)
    qq=ik(0.0,0.278-0.08*frac)
    for leg in LEGS:
        for n,qd in zip(JN[leg],[0,qq[0],qq[1]]):
            j=idx[n]; js=p.getJointState(rid,j); kind=n.split('_')[1]
            tau=Kp[kind]*(qd-js[0])-Kd[kind]*js[1]
            tau=max(-eff[kind],min(eff[kind],tau))
            p.setJointMotorControl2(rid,j,p.TORQUE_CONTROL,force=tau)
    p.stepSimulation()
    if i%20==0:
        jt=idx["FL_thigh_joint"]; jc=idx["FL_calf_joint"]
        print(i,"target",round(qq[0],3),round(qq[1],3),"actual",round(p.getJointState(rid,jt)[0],3),round(p.getJointState(rid,jc)[0],3),"applied",round(p.getJointState(rid,jt)[3],1),round(p.getJointState(rid,jc)[3],1))
p.disconnect()
