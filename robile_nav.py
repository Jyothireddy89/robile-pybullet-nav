import time
import numpy as np
import pybullet as p
import pybullet_data

# ---------- CONFIG ---------  
URDF_PATH = "/home/jyothi/ros2_ws/robile_clean.urdf"
START = [-3.5, -3.5, 0.1]
GOAL  = [3.5, 3.5]
DRAW_RAYS = True          # set False if the GUI feels slow
NUM_RAYS = 90
RAY_LEN = 5.0

# ---------- ENVIRONMENT ----------
def add_walls():
    def box(half, pos, color=(0.6, 0.3, 0.2, 1)):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
        return p.createMultiBody(0, col, vis, basePosition=pos)
    t, h, L = 0.1, 0.5, 5.0
    box([L, t, h], [0,  L, h]); box([L, t, h], [0, -L, h])   # N, S walls
    box([t, L, h], [L, 0, h]); box([t, L, h], [-L, 0, h])    # E, W walls
    box([0.4, 0.4, h], [2.0,  1.0, h])                       # obstacles
    box([0.4, 0.4, h], [-1.5, 2.0, h])
    box([0.5, 0.5, h], [1.0, -2.5, h])

# ---------- LIDAR (ray casting) ----------
def lidar_scan(robot, ray_ids):
    pos, orn = p.getBasePositionAndOrientation(robot)
    yaw = p.getEulerFromQuaternion(orn)[2]
    z = pos[2] + 0.3
    angles = np.linspace(-np.pi, np.pi, NUM_RAYS, endpoint=False)
    world_a = angles + yaw
    starts = [[pos[0], pos[1], z]] * NUM_RAYS
    ends = [[pos[0] + RAY_LEN*np.cos(a), pos[1] + RAY_LEN*np.sin(a), z] for a in world_a]
    results = p.rayTestBatch(starts, ends)

    dists = np.full(NUM_RAYS, RAY_LEN)
    for i, r in enumerate(results):
        hit_id, frac = r[0], r[2]
        if hit_id != -1 and hit_id != robot:
            dists[i] = frac * RAY_LEN
        if DRAW_RAYS:
            hit_pt = [starts[i][0] + dists[i]*np.cos(world_a[i]),
                      starts[i][1] + dists[i]*np.sin(world_a[i]), z]
            col = [1, 0, 0] if dists[i] < RAY_LEN else [0, 1, 0]
            ray_ids[i] = p.addUserDebugLine(starts[i], hit_pt, col,
                                            replaceItemUniqueId=ray_ids[i])
    return angles, dists

# ---------- CONTROLLER (potential field) ----------
def compute_velocity(pos, yaw, goal, angles, dists,
                     k_att=1.0, k_rep=0.5, influence=1.2, v_max=0.8):
    pos = np.array(pos[:2])
    to_goal = np.array(goal) - pos
    dg = np.linalg.norm(to_goal)
    f = k_att * to_goal / dg if dg > 1e-6 else np.zeros(2)
    for a, d in zip(angles, dists):
        if 1e-3 < d < influence:
            wa = a + yaw
            mag = k_rep * (1.0/d - 1.0/influence) / (d*d)
            f -= mag * np.array([np.cos(wa), np.sin(wa)])
    sp = np.linalg.norm(f)
    if sp > v_max:
        f = f / sp * v_max
    return [float(f[0]), float(f[1]), 0.0]


# ---------- MAIN ----------
def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    dt = 1.0/240.0
    p.setTimeStep(dt)

    p.loadURDF("plane.urdf")
    add_walls()
    robot = p.loadURDF(URDF_PATH, START, p.getQuaternionFromEuler([0, 0, 0]))

    # passive wheels: kill default motors so they don't fight the base motion
    for j in range(p.getNumJoints(robot)):
        p.setJointMotorControl2(robot, j, p.VELOCITY_CONTROL, force=0)

    for _ in range(240):          # settle ~1s
        p.stepSimulation()

    ray_ids = [-1] * NUM_RAYS
    while True:
        pos, orn = p.getBasePositionAndOrientation(robot)
        yaw = p.getEulerFromQuaternion(orn)[2]
        if np.linalg.norm(np.array(GOAL) - np.array(pos[:2])) < 0.3:
            print("Goal reached.")
            break
        angles, dists = lidar_scan(robot, ray_ids)
        vel = compute_velocity(pos, yaw, GOAL, angles, dists)
        p.resetBaseVelocity(robot, vel, [0, 0, 0])
        p.stepSimulation()
        time.sleep(dt*5)

    time.sleep(15)
    p.disconnect()

if __name__ == "__main__":
    main()
