import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image

p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
plane=p.loadURDF('plane.urdf')
p.setAdditionalSearchPath('/home/inkoziev/github/unitree_ros/robots')
p.setGravity(0,0,-9.81)
p.setPhysicsEngineParameter(fixedTimeStep=1/240., numSolverIterations=50, numSubSteps=1)
rid=p.loadURDF('go2_description/urdf/go2_description.urdf', basePosition=[0,0,0.3])
# visual-only grid
vs=p.createVisualShape(p.GEOM_BOX, halfExtents=[0.005,3.0,0.0005], rgbaColor=[0.45,0.45,0.45,1])
for x in range(-2,9):
    p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs, basePosition=[x,0,0.001], useMaximalCoordinates=True)
vs2=p.createVisualShape(p.GEOM_BOX, halfExtents=[6.0,0.005,0.0005], rgbaColor=[0.45,0.45,0.45,1])
for y in range(-3,4):
    p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs2, basePosition=[3,y,0.001], useMaximalCoordinates=True)
# markers
for x in range(0,7):
    vm=p.createVisualShape(p.GEOM_BOX, halfExtents=[0.02,0.02,0.03], rgbaColor=[0.9,0.2,0.2,1])
    p.createMultiBody(baseMass=0, baseVisualShapeIndex=vm, basePosition=[x,0.25,0.03], useMaximalCoordinates=True)
p.resetDebugVisualizerCamera(2.2, 50, -25, [0,0,0.3])
w,h=640,480
view=p.computeViewMatrixFromYawPitchRoll([0,0,0.28],2.2,50,-25,0,2)
proj=p.computeProjectionMatrixFOV(60,w/h,0.05,100)
img=p.getCameraImage(w,h,view,proj,renderer=p.ER_TINY_RENDERER)
rgb=np.reshape(img[2],(h,w,4))[:,:,:3].astype(np.uint8)
Image.fromarray(rgb).save('test_render.png')
print('saved', rgb.shape, rgb.mean())
p.disconnect()
