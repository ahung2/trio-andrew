import os
os.environ["MUJOCO_GL"] = "egl"
import pathlib, mujoco, numpy as np, subprocess, pickle
from tinympc.interface import TinyMPC

# =============================================================================
# Collect rollouts for RAYA recoverability predictor training
# Labels each timestep with min future margin over recovery horizon
# =============================================================================

NX = 37
NU = 12
N  = 25
DT = 0.01
H_FAIL = 0.15       # trunk height failure threshold
H_REC  = 50         # recovery horizon (50 steps = 0.5s)
N_EPISODES = 150    # episodes per disturbance condition
SIM_TIME = 5.0     # seconds per episode

model_path = pathlib.Path('/home/ahung2/mujoco_mpc_new/build/mjpc/tasks/quadruped/task_hill.xml')
model = mujoco.MjModel.from_xml_path(str(model_path))
data  = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

x_ref = np.concatenate([data.qpos.copy(), np.zeros(model.nv)])
u_nom = data.qpos[7:19].copy()

u_min = np.array([-0.8029, -1.9472, -0.8965] * 4)
u_max = np.array([ 0.8029,  3.2888,  0.8837] * 4)

q_diag = np.array([
    1.0,   1.0,   500.0,
    100.0, 100.0, 100.0, 100.0,
    10.0,  10.0,  10.0,
    10.0,  10.0,  10.0,
    10.0,  10.0,  10.0,
    10.0,  10.0,  10.0,
    1.0,   1.0,   50.0,
    10.0,  10.0,  10.0,
    1.0,   1.0,   1.0,
    1.0,   1.0,   1.0,
    1.0,   1.0,   1.0,
    1.0,   1.0,   1.0,
])
Q = np.diag(q_diag)
R = np.diag(np.ones(NU) * 0.01)

def get_state(data):
    return np.concatenate([data.qpos, data.qvel])

def margin(x):
    return x[2] - H_FAIL  # trunk height above failure

def label_rollout(margins, H_rec):
    """For each timestep, min future margin over recovery horizon."""
    T = len(margins)
    labels = np.zeros(T)
    for t in range(T):
        labels[t] = np.min(margins[t:min(t+H_rec, T)])
    return labels

def get_features(data):
    """Deployable features for recoverability predictor (per RAYA paper)."""
    trunk_height   = data.qpos[2]
    trunk_zvel     = data.qvel[2]
    # tilt: angle between trunk z-axis and world z-axis
    quat = data.qpos[3:7]
    R_mat = np.zeros(9)
    mujoco.mju_quat2Mat(R_mat, quat)
    trunk_zaxis = R_mat[6:9]  # third column = z-axis of trunk
    tilt = np.arccos(np.clip(trunk_zaxis[2], -1, 1))
    # angular rate magnitude
    ang_rate = np.linalg.norm(data.qvel[3:6])
    # actuation authority: how far from limits
    ctrl_range = u_max - u_min
    ctrl_normalized = (data.ctrl - u_min) / (ctrl_range + 1e-8)
    authority = np.mean(np.minimum(ctrl_normalized, 1 - ctrl_normalized))
    # joint velocity magnitude
    joint_vel_norm = np.linalg.norm(data.qvel[6:])

    return np.array([
        trunk_height,
        trunk_zvel,
        tilt,
        ang_rate,
        authority,
        joint_vel_norm,
    ])

def linearize_once(model, data, u0, eps=1e-4):
    qpos0 = data.qpos.copy()
    qvel0 = data.qvel.copy()

    def step_from(qpos, qvel, ctrl):
        d = mujoco.MjData(model)
        d.qpos[:] = qpos
        d.qvel[:] = qvel
        d.ctrl[:] = ctrl
        mujoco.mj_step(model, d)
        return np.concatenate([d.qpos, d.qvel])

    x1_nom = step_from(qpos0, qvel0, u0)
    x0 = get_state(data)
    A = np.zeros((NX, NX))
    for i in range(model.nq):
        qp = qpos0.copy(); qp[i] += eps
        A[:, i] = (step_from(qp, qvel0, u0) - x1_nom) / eps
    for i in range(model.nv):
        qv = qvel0.copy(); qv[i] += eps
        A[:, model.nq + i] = (step_from(qpos0, qv, u0) - x1_nom) / eps
    B = np.zeros((NX, NU))
    for i in range(NU):
        up = u0.copy(); up[i] += eps
        B[:, i] = (step_from(qpos0, qvel0, up) - x1_nom) / eps
    f = x1_nom - A @ x0 - B @ u0
    return A, B, f

# --- setup TinyMPC once ---
print("Setting up TinyMPC...")
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)
A0, B0, f0 = linearize_once(model, data, u_nom)
prob = TinyMPC()
prob.setup(
    A=A0, B=B0, Q=Q, R=R, N=N,
    fdyn=f0,
    u_min=u_min, u_max=u_max,
    rho=10.0,
    max_iter=200,
    check_termination=25,
    en_input_bound=True,
    verbose=False
)
prob.set_x_ref(x_ref)
prob.set_u_ref(u_nom)
print("TinyMPC ready")

# --- disturbance conditions ---
# Each condition: (name, frictionloss_scale, force_disturbance_std)
conditions = [
    ("nominal",        1.0,   0.0),
    ("med_dist",       1.0,  30.0),
    ("high_dist",      1.0,  60.0),
    ("extreme_dist",   1.0, 100.0),
    ("low_fric",       0.1,  30.0),
    ("med_fric",       0.1,  60.0),
    ("high_fric_dist", 0.1, 100.0),
]

all_data = []  # list of dicts: {features, margins, labels, condition, seed}

for cond_name, fric_scale, force_std in conditions:
    print(f"\nCondition: {cond_name} (fric={fric_scale}, force_std={force_std})")
    cond_data = []

    for ep in range(N_EPISODES):
        rng = np.random.default_rng(ep)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        # small random initial perturbation
        data.qpos[7:] += rng.normal(0, 0.05, 12)
        data.qvel[:] += rng.normal(0, 0.1, 18)
        mujoco.mj_forward(model, data)

        features_ep = []
        margins_ep  = []
        t = 0.0

        while t < SIM_TIME:
            x0 = get_state(data)
            feat = get_features(data)
            m = margin(x0)

            features_ep.append(feat)
            margins_ep.append(m)

            # apply external disturbance force to trunk
            if force_std > 0:
                data.xfrc_applied[1, :3] = rng.normal(0, force_std, 3)

            # apply friction scaling to foot geoms
            for gid in range(model.ngeom):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
                if name and 'foot' in name.lower():
                    model.geom_friction[gid, 0] = 0.8 * fric_scale

            prob.set_x0(x0)
            output = prob.solve()
            u = np.array(output['controls'])
            if u.ndim > 1:
                u = u[:, 0]
            u = np.clip(u, u_min, u_max)
            data.ctrl[:] = u
            mujoco.mj_step(model, data)
            t += DT

            if not np.isfinite(data.qpos).all() or data.qpos[2] < 0.05:
                break

        margins_arr  = np.array(margins_ep)
        features_arr = np.array(features_ep)
        labels_arr   = label_rollout(margins_arr, H_REC)

        cond_data.append({
            'features': features_arr,
            'margins':  margins_arr,
            'labels':   labels_arr,
            'condition': cond_name,
            'seed': ep,
            'survived': t >= SIM_TIME,
        })

        if ep % 20 == 0:
            surv = sum(d['survived'] for d in cond_data)
            print(f"  ep {ep:3d}/{N_EPISODES}  survived={surv}/{len(cond_data)}")

    all_data.extend(cond_data)
    surv = sum(d['survived'] for d in cond_data)
    print(f"  Done. Survived: {surv}/{N_EPISODES}")

# --- save dataset ---
out_path = pathlib.Path('/home/ahung2/trio-andrew/quadruped-hill-mpc/rollout_data.pkl')
with open(out_path, 'wb') as f:
    pickle.dump(all_data, f)
print(f"\nSaved {len(all_data)} episodes to {out_path}")
print(f"Total timesteps: {sum(len(d['features']) for d in all_data)}")

subprocess.run(["git", "-C", "/home/ahung2/trio-andrew", "add", "quadruped-hill-mpc/collect_rollouts.py"], check=True)
subprocess.run(["git", "-C", "/home/ahung2/trio-andrew", "commit", "-m", "add rollout collection script for RAYA training"], check=True)
subprocess.run(["git", "-C", "/home/ahung2/trio-andrew", "push"], check=True)
print("Pushed to GitHub")
