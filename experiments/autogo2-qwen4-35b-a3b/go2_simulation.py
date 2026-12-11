import pybullet as p
import pybullet_data
import time


def load_and_visualize_urdf(urdf_relative_path, base_zpos):
    physics_client = p.connect(p.GUI)  # change to p.DIRECT for headless run

    # Load a ground plane
    p.setAdditionalSearchPath(pybullet_data.getDataPath())  # Default PyBullet data
    plane_id = p.loadURDF("plane.urdf")

    # Set additional search paths for meshes
    p.setAdditionalSearchPath("/home/inkoziev/github/unitree_ros/robots")  # Repository data

    # Set gravity and basic environment
    p.setGravity(0, 0, -9.81)

    # Load a ground plane
    #plane_id = p.loadURDF("plane.urdf")

    # Load the specified URDF
    full_urdf_path = urdf_relative_path

    # Load robot at a position above ground
    robot_id = p.loadURDF(full_urdf_path, basePosition=[0, 0, base_zpos])
    print(f"Successfully loaded robot with ID: {robot_id}")

    # Get and print joint information
    num_joints = p.getNumJoints(robot_id)
    print(f"Robot has {num_joints} joints")

    # Print joint info
    n_revolving_joints = 0
    for i in range(num_joints):
        joint_info = p.getJointInfo(robot_id, i)
        print(f"Joint {i}: {joint_info[1].decode('utf-8')} - Type: {joint_info[2]}")

        if joint_info[2] == p.JOINT_REVOLUTE:
            n_revolving_joints += 1

            jointDamping = joint_info[6]
            jointFriction = joint_info[7]
            jointLowerLimit = joint_info[8]
            jointUpperLimit = joint_info[9]
            jointMaxTorque = joint_info[10]
            jointMaxVelocity = joint_info[11]

    print(f"\nNumber of revolving joints: {n_revolving_joints}")

    # Set camera position for better view
    p.resetDebugVisualizerCamera(
        cameraDistance=1.5,
        cameraYaw=50,
        cameraPitch=-35,
        cameraTargetPosition=[0, 0, 0.5]
    )

    # Run simulation loop
    try:
        while True:
            if robot_id:
                # Optional: Add some small movement to see joints better
                # Get current simulation time
                current_time = time.time()

                # Example: Slightly move the head if it exists (joint indices may vary)
                # This is just a demonstration - adjust joint indices based on your robot
                pass

            p.stepSimulation()
            time.sleep(1. / 240.)  # Run at 240 Hz simulation steps
    except KeyboardInterrupt:
        print("\nSimulation stopped by user")
    finally:
        p.disconnect()


# Main execution
if __name__ == "__main__":
    # 12 DOF UniTree Go2 dog
    load_and_visualize_urdf("go2_description/urdf/go2_description.urdf", base_zpos=0.45)
