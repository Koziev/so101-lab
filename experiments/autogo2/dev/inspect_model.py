import pybullet as p
import pybullet_data

p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")
p.setAdditionalSearchPath("/home/inkoziev/github/unitree_ros/robots")
p.setGravity(0, 0, -9.81)
rid = p.loadURDF("go2_description/urdf/go2_description.urdf", basePosition=[0, 0, 0.32])
print("num joints", p.getNumJoints(rid))
for i in range(p.getNumJoints(rid)):
    ji = p.getJointInfo(rid, i)
    print(i, ji[1].decode(), "type", ji[2], "link", ji[12].decode(),
          "axis", ji[13], "limits", ji[8], ji[9],
          "effort", ji[10], "vel", ji[11], "damp", ji[6], "fric", ji[7],
          "parent", ji[16])
print("base dynamics", p.getDynamicsInfo(rid, -1))
for i in range(p.getNumJoints(rid)):
    if p.getJointInfo(rid, i)[2] == p.JOINT_REVOLUTE:
        print("dyn", i, p.getDynamicsInfo(rid, i))
p.disconnect()
