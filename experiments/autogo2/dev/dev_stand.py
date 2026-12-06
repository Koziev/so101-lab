import math, time
import pybullet as p
import pybullet_data

L = 0.213
R_FOOT = 0.022

def leg_ik(x, drop):
    # x forward, drop downward positive
    r2 = x*x + drop*drop
    c = (r2 - 2*L*L) / (2*L*L)
    c = max(-1.0, min(1.0, c))
    a2 = math.acos(c)  # 0..pi
    beta = math.atan2(L*math.sin(a2), L + L*math.cos(a2))
    phi = math.atan2(x, drop)
    a1 = phi - beta
    return -a1, -a2

def connect():
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")
    p.setAdditionalSearchPath("/home/inkoziev/github/unitree_ros/robots")
    p.setGravity(0,0,-9.81)
    p.setPhysicsEngineParameter(fixedTimeStep=1/240., numSolverIterations=50, numSubSteps=1)
    rid = p.loadURDF("go2_description/urdf/go2_description.urdf", basePosition=[0,0,0.30])
    return rid

joint_names = {}
for leg in ["FL","FR","RL","RR"]:
    joint_names[leg] = [f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint"]

def main(h=0.30):
    rid = connect()
    idx = {}
    for leg,names in joint_names.items():
        for n in names:
            for i in range(p.getNumJoints(rid)):
                if p.getJointInfo(rid,i)[1].decode()==n:
                    idx[n]=i
    drop = h - R_FOOT
    q1,q2 = leg_ik(0.0, drop)
    stand = {}
    for leg in joint_names:
        stand[leg]=[0.0,q1,q2]
    for leg,names in joint_names.items():
        for n,q in zip(names,stand[leg]):
            p.resetJointState(rid, idx[n], q, 0.0)
    p.resetBasePositionAndOrientation(rid,[0,0,h],[0,0,0,1])
    p.resetBaseVelocity(rid,[0,0,0],[0,0,0])
    Kp = {"hip":60.,"thigh":80.,"calf":100.}
    Kd = {"hip":1.5,"thigh":2.0,"calf":2.5}
    eff = {"hip":23.7,"thigh":23.7,"calf":45.43}
    for i in range(2000):
        for leg,names in joint_names.items():
            for n,qdes in zip(names,stand[leg]):
                j=idx[n]
                js=p.getJointState(rid,j)
                kind=n.split('_')[1]
                tau = Kp[kind]*(qdes-js[0]) + Kd[kind]*(0-js[1])
                tau = max(-eff[kind], min(eff[kind], tau))
                p.setJointMotorControl2(rid,j,p.TORQUE_CONTROL,force=tau)
        p.stepSimulation()
        if i%240==0:
            pos,orn=p.getBasePositionAndOrientation(rid)
            euler=p.getEulerFromQuaternion(orn)
            print(i, "z", round(pos[2],4), "xy", round(pos[0],3), round(pos[1],3), "rpy", [round(math.degrees(a),2) for a in euler])
    p.disconnect()

if __name__=="__main__":
    main()
