import math
import pybullet as p
import pybullet_data

L=0.213
def ik(x,drop):
    r2=x*x+drop*drop; c=max(-1,min(1,(r2-2*L*L)/(2*L*L))); a2=math.acos(c)
    beta=math.atan2(L*math.sin(a2),L+L*math.cos(a2)); phi=math.atan2(x,drop); a1=phi-beta
    return -a1,-a2

def run(g, disable_collisions, other_joints_stand, label):
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")
    p.setAdditionalSearchPath("/home/inkoziev/github/unitree_ros/robots")
    p.setGravity(0,0,g)
    p.setPhysicsEngineParameter(fixedTimeStep=1/240.,numSolverIterations=50,numSubSteps=1)
    rid=p.loadURDF("go2_description/urdf/go2_description.urdf",basePosition=[0,0,1.0],useFixedBase=True)
    idx={p.getJointInfo(rid,i)[1].decode():i for i in range(p.getNumJoints(rid))}
    q1,q2=ik(0,0.278)
    if other_joints_stand:
        for leg in ["FL","FR","RL","RR"]:
            for n,q in zip([f"{leg}_hip_joint",f"{leg}_thigh_joint",f"{leg}_calf_joint"],[0,q1,q2]):
                p.resetJointState(rid,idx[n],q,0.0)
    else:
        # just reset FL thigh to stand, leave others zero
        p.resetJointState(rid,idx["FL_thigh_joint"],q1,0.0)
    if disable_collisions:
        for i in range(-1,p.getNumJoints(rid)):
            p.setCollisionFilterGroupMask(rid,i,0,0)
    j=idx["FL_thigh_joint"]
    print("===",label,"start",p.getJointState(rid,j)[0])
    for i in range(240):
        p.setJointMotorControl2(rid,j,p.TORQUE_CONTROL,force=10.0)
        p.stepSimulation()
    print("end",p.getJointState(rid,j))
    p.disconnect()

run(0,False,True,"grav0_col_stand")
run(0,True,True,"grav0_nocol_stand")
run(-9.81,True,True,"grav_nocol_stand")
run(0,True,False,"grav0_nocol_onlythigh")
