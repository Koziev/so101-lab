import math, sys, time
import pybullet as p
import pybullet_data

L = 0.213
R_FOOT = 0.022
DT = 1/240.

LEGS = {
    "FL": dict(hip_x=0.1934, hip_y=0.0465, side=+1, pair=0),
    "FR": dict(hip_x=0.1934, hip_y=-0.0465, side=-1, pair=1),
    "RL": dict(hip_x=-0.1934, hip_y=0.0465, side=+1, pair=1),
    "RR": dict(hip_x=-0.1934, hip_y=-0.0465, side=-1, pair=0),
}
JNAMES = {leg: [f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint"] for leg in LEGS}

def leg_ik(x, drop):
    r2 = x*x + drop*drop
    c = max(-1.0, min(1.0, (r2 - 2*L*L) / (2*L*L)))
    a2 = math.acos(c)
    beta = math.atan2(L*math.sin(a2), L + L*math.cos(a2))
    phi = math.atan2(x, drop)
    a1 = phi - beta
    return -a1, -a2

def wrap(a):
    return (a + math.pi) % (2*math.pi) - math.pi

class Sim:
    def __init__(self, h=0.30, repair_asset_mass=False):
        p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF("plane.urdf")
        p.setAdditionalSearchPath("/home/inkoziev/github/unitree_ros/robots")
        p.setGravity(0,0,-9.81)
        p.setPhysicsEngineParameter(fixedTimeStep=DT, numSolverIterations=50, numSubSteps=1)
        self.rid = p.loadURDF("go2_description/urdf/go2_description.urdf", basePosition=[0,0,0.30])
        self.idx = {}
        for i in range(p.getNumJoints(self.rid)):
            self.idx[p.getJointInfo(self.rid,i)[1].decode()] = i
        if repair_asset_mass:
            for i in range(p.getNumJoints(self.rid)):
                name = p.getJointInfo(self.rid,i)[1].decode()
                if "calflower" in name:
                    p.changeDynamics(self.rid, i, mass=0.001,
                                     localInertiaDiagonal=[1e-7,1e-7,1e-7])
        # Disable PyBullet's default joint motors so explicit torque control is authoritative.
        for i in range(p.getNumJoints(self.rid)):
            if p.getJointInfo(self.rid, i)[2] == p.JOINT_REVOLUTE:
                p.setJointMotorControl2(self.rid, i, p.VELOCITY_CONTROL, targetVelocity=0, force=0.0)
        self.h = h
        self.reset_stand()
    def reset_stand(self):
        drop = self.h - R_FOOT
        q1,q2 = leg_ik(0.0, drop)
        for leg in LEGS:
            for n,q in zip(JNAMES[leg],[0.0,q1,q2]):
                p.resetJointState(self.rid,self.idx[n],q,0.0)
        p.resetBasePositionAndOrientation(self.rid,[0,0,self.h],[0,0,0,1])
        p.resetBaseVelocity(self.rid,[0,0,0],[0,0,0])
    def state(self):
        pos,orn = p.getBasePositionAndOrientation(self.rid)
        e = p.getEulerFromQuaternion(orn)
        lin,_ = p.getBaseVelocity(self.rid)
        return pos,e,lin
    def step(self, targets, Kp, Kd, eff):
        for leg in LEGS:
            for n,qdes in zip(JNAMES[leg], targets[leg]):
                j=self.idx[n]; js=p.getJointState(self.rid,j)
                kind=n.split('_')[1]
                tau = Kp[kind]*(qdes-js[0]) - Kd[kind]*js[1]
                tau = max(-eff[kind], min(eff[kind], tau))
                p.setJointMotorControl2(self.rid,j,p.TORQUE_CONTROL,force=tau)
        p.stepSimulation()

def main(stride=0.06, T=0.5, duty=0.6, lift=0.05, h=0.30, ramp=1.5, dur=10.0,
         k_head=0.8, k_yawrate=0.08, k_lat=0.5, gains=(60.,80.,100.), kds=(1.5,2.0,2.5),
         verbose=True, repair_asset_mass=False):
    sim=Sim(h, repair_asset_mass=repair_asset_mass)
    Kp={"hip":gains[0],"thigh":gains[1],"calf":gains[2]}
    Kd={"hip":kds[0],"thigh":kds[1],"calf":kds[2]}
    eff={"hip":23.7,"thigh":23.7,"calf":45.43}
    drop = h - R_FOOT
    # settle
    q1,q2 = leg_ik(0.0, drop)
    stand={leg:[0.0,q1,q2] for leg in LEGS}
    for _ in range(480):
        sim.step(stand,Kp,Kd,eff)
    pos0,e0,_=sim.state()
    yaw0=e0[2]
    print("start pos",pos0,"yaw0",math.degrees(yaw0))
    t=0.0; phase=0.0; step=0
    last_print=0
    maxroll=maxpitch=maxyaw=0.0; maxlat=0.0
    while t < dur:
        t += DT
        ramp_f = min(1.0, t/ramp)
        stride_eff = stride*ramp_f
        phase = (phase + DT/T) % 1.0
        pos,e,lin=sim.state()
        yaw=e[2]
        # heading & lateral - use initial line
        c,s=math.cos(yaw0),math.sin(yaw0)
        dx=pos[0]-pos0[0]; dy=pos[1]-pos0[1]
        fwd = c*dx+s*dy
        lat = -s*dx+c*dy
        yaw_rate = p.getBaseVelocity(sim.rid)[1][2]
        head_err = wrap(yaw0 - k_lat*lat - yaw)  # steer back to line
        dstride = k_head*head_err - k_yawrate*yaw_rate
        targets={}
        for leg,info in LEGS.items():
            offset = 0.5 if info["pair"] else 0.0
            pl = (phase+offset)%1.0
            leg_stride = stride_eff + (dstride if info["side"]>0 else -dstride)*ramp_f
            # wait: left stride = stride - d, right = stride + d
            if info["side"]>0:
                leg_stride = stride_eff - dstride*ramp_f
            else:
                leg_stride = stride_eff + dstride*ramp_f
            if pl < duty:
                x = -0.5*leg_stride + leg_stride*(pl/duty)  # wrong? start -? 
                # at pl=0 want +0.5*stride. use below
                x = 0.5*leg_stride - leg_stride*(pl/duty)
                z = 0.0
            else:
                sw=(pl-duty)/(1-duty)
                sm=0.5*(1-math.cos(math.pi*sw))
                x = -0.5*leg_stride + leg_stride*sm
                z = lift*0.5*(1-math.cos(2*math.pi*sw))
            q1,q2=leg_ik(x, drop - z)
            targets[leg]=[0.0,q1,q2]
        sim.step(targets,Kp,Kd,eff)
        step+=1
        lat_abs=abs(lat)
        maxlat=max(maxlat,lat_abs)
        maxyaw=max(maxyaw,abs(math.degrees(wrap(yaw-yaw0))))
        maxroll=max(maxroll,abs(math.degrees(e[0]))); maxpitch=max(maxpitch,abs(math.degrees(e[1])))
        if t-last_print>=2.0:
            last_print=t
            print(f"t {t:.2f} fwd {fwd:.3f} lat {lat:.3f} h {pos[2]:.3f} yaw {math.degrees(wrap(yaw-yaw0)):.2f} r/p {math.degrees(e[0]):.1f}/{math.degrees(e[1]):.1f} stride {stride_eff:.3f}")
    print("FINAL fwd",fwd,"lat",lat,"maxlat",maxlat,"maxyaw",maxyaw,"maxroll",maxroll,"maxpitch",maxpitch)
    p.disconnect()

if __name__=="__main__":
    main()
