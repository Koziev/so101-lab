import math
import pybullet as p
import pybullet_data

DT=1/240.
L=0.213; R_FOOT=0.022
LEGS={
 "FL":dict(hip_x=0.1934,hip_y=0.0465,side=+1),
 "FR":dict(hip_x=0.1934,hip_y=-0.0465,side=-1),
 "RL":dict(hip_x=-0.1934,hip_y=0.0465,side=+1),
 "RR":dict(hip_x=-0.1934,hip_y=-0.0465,side=-1),
}
JN={leg:[f"{leg}_hip_joint",f"{leg}_thigh_joint",f"{leg}_calf_joint"] for leg in LEGS}

def ik(x,drop):
    r2=x*x+drop*drop; c=max(-1,min(1,(r2-2*L*L)/(2*L*L))); a2=math.acos(c)
    beta=math.atan2(L*math.sin(a2),L+L*math.cos(a2)); phi=math.atan2(x,drop); a1=phi-beta
    return -a1,-a2

def wrap(a): return (a+math.pi)%(2*math.pi)-math.pi

class Sim:
    def __init__(self,h=0.30,repair=False):
        p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath()); p.loadURDF("plane.urdf")
        p.setAdditionalSearchPath("/home/inkoziev/github/unitree_ros/robots")
        p.setGravity(0,0,-9.81)
        p.setPhysicsEngineParameter(fixedTimeStep=DT,numSolverIterations=50,numSubSteps=1)
        self.rid=p.loadURDF("go2_description/urdf/go2_description.urdf",basePosition=[0,0,h])
        self.idx={p.getJointInfo(self.rid,i)[1].decode():i for i in range(p.getNumJoints(self.rid))}
        if repair:
            for i in range(p.getNumJoints(self.rid)):
                if "calflower" in p.getJointInfo(self.rid,i)[1].decode():
                    p.changeDynamics(self.rid,i,mass=0.001,localInertiaDiagonal=[1e-7]*3)
        for i in range(p.getNumJoints(self.rid)):
            if p.getJointInfo(self.rid,i)[2]==p.JOINT_REVOLUTE:
                p.setJointMotorControl2(self.rid,i,p.VELOCITY_CONTROL,targetVelocity=0,force=0.0)
        self.h=h; self.reset_stand()
    def reset_stand(self):
        q1,q2=ik(0,self.h-R_FOOT)
        for leg in LEGS:
            for n,q in zip(JN[leg],[0,q1,q2]): p.resetJointState(self.rid,self.idx[n],q,0.0)
        p.resetBasePositionAndOrientation(self.rid,[0,0,self.h],[0,0,0,1])
        p.resetBaseVelocity(self.rid,[0,0,0],[0,0,0])
    def state(self):
        pos,orn=p.getBasePositionAndOrientation(self.rid); e=p.getEulerFromQuaternion(orn); lin,ang=p.getBaseVelocity(self.rid)
        return pos,e,lin,ang
    def step(self,targets,Kp,Kd,eff):
        for leg in LEGS:
            for n,qd in zip(JN[leg],targets[leg]):
                j=self.idx[n]; js=p.getJointState(self.rid,j); kind=n.split('_')[1]
                tau=Kp[kind]*(qd-js[0])-Kd[kind]*js[1]
                tau=max(-eff[kind],min(eff[kind],tau))
                p.setJointMotorControl2(self.rid,j,p.TORQUE_CONTROL,force=tau)
        p.stepSimulation()

def run(T=1.2,duty=0.8,stride=0.12,lift=0.06,h=0.30,ramp=1.5,dur=10.0,
        gains=(150,250,350),kds=(4,6,8),offsets=None,repair=False,verbose=True,
        k_head=0.0,k_yawrate=0.0,k_lat=0.0):
    if offsets is None:
        offsets={"RL":0.0,"FL":0.25,"RR":0.5,"FR":0.75}  # lateral sequence
    sim=Sim(h,repair)
    Kp={"hip":gains[0],"thigh":gains[1],"calf":gains[2]}
    Kd={"hip":kds[0],"thigh":kds[1],"calf":kds[2]}
    eff={"hip":23.7,"thigh":23.7,"calf":45.43}
    drop=h-R_FOOT
    q1,q2=ik(0,drop); stand={leg:[0,q1,q2] for leg in LEGS}
    for _ in range(480): sim.step(stand,Kp,Kd,eff)
    pos0,e0,_,_=sim.state(); yaw0=e0[2]
    t=0.0; phase=0.0; last=0
    maxlat=0; maxyaw=0; maxroll=0; maxpitch=0
    while t<dur:
        t+=DT; ramp_f=min(1.0,t/ramp); s_eff=stride*ramp_f
        phase=(phase+DT/T)%1.0
        pos,e,lin,ang=sim.state(); yaw=e[2]
        c,s=math.cos(yaw0),math.sin(yaw0); dx=pos[0]-pos0[0]; dy=pos[1]-pos0[1]
        fwd=c*dx+s*dy; lat=-s*dx+c*dy
        yr=ang[2]
        head_err=wrap(yaw0 - k_lat*lat - yaw)
        dstride=k_head*head_err - k_yawrate*yr
        targets={}
        for leg,info in LEGS.items():
            pl=(phase+offsets[leg])%1.0
            ls=s_eff + (dstride if info["side"]<0 else -dstride)*ramp_f
            if pl<duty:
                x=0.5*ls-ls*(pl/duty); z=0.0
            else:
                sw=(pl-duty)/(1-duty); sm=0.5*(1-math.cos(math.pi*sw))
                x=-0.5*ls+ls*sm; z=lift*0.5*(1-math.cos(2*math.pi*sw))
            qq=ik(x,drop-z); targets[leg]=[0,qq[0],qq[1]]
        sim.step(targets,Kp,Kd,eff)
        maxlat=max(maxlat,abs(lat)); maxyaw=max(maxyaw,abs(math.degrees(wrap(yaw-yaw0))))
        maxroll=max(maxroll,abs(math.degrees(e[0]))); maxpitch=max(maxpitch,abs(math.degrees(e[1])))
        if verbose and t-last>=2.0:
            last=t
            print(f"t {t:.2f} fwd {fwd:.3f} lat {lat:.3f} h {pos[2]:.3f} yaw {math.degrees(wrap(yaw-yaw0)):.2f} r/p {math.degrees(e[0]):.1f}/{math.degrees(e[1]):.1f}")
    print(f"FINAL fwd {fwd:.4f} lat {lat:.4f} maxlat {maxlat:.4f} maxyaw {maxyaw:.2f} maxroll {maxroll:.2f} maxpitch {maxpitch:.2f}")
    p.disconnect()
    return fwd,lat,maxlat,maxyaw

if __name__=="__main__":
    for gains,kds in [((60,80,100),(1.5,2,2.5)),((150,250,350),(4,6,8)),((300,500,700),(8,12,16))]:
        print("CASE",gains)
        run(gains=gains,kds=kds,dur=10.0)
