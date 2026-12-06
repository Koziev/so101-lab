import math
import pybullet as p
import pybullet_data
import dev_trot as D

# Test torque control free joint: gravity off, robot in air
p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")
p.setAdditionalSearchPath("/home/inkoziev/github/unitree_ros/robots")
p.setGravity(0,0,0)
p.setPhysicsEngineParameter(fixedTimeStep=1/240., numSolverIterations=50, numSubSteps=1)
rid=p.loadURDF("go2_description/urdf/go2_description.urdf", basePosition=[0,0,1.0], useFixedBase=True)
idx={}
for i in range(p.getNumJoints(rid)):
    idx[p.getJointInfo(rid,i)[1].decode()]=i
j=idx["FL_thigh_joint"]
p.resetJointState(rid,j,0.0,0.0)
print("start q", p.getJointState(rid,j))
for i in range(240):
    p.setJointMotorControl2(rid,j,p.TORQUE_CONTROL,force=10.0)
    p.stepSimulation()
    if i%40==0:
        print(i, p.getJointState(rid,j))
p.disconnect()
