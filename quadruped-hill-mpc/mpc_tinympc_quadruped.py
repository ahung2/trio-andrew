import os
os.environ["MUJOCO_GL"] = "egl"
import pathlib, mujoco, imageio, numpy as np, subprocess
from tinympc.interface import TinyMPC

NX = 37
NU = 12
N  = 25
DT = 0.01

model_path = pathlib.Path('/home/ahung2/mujoco_mpc_new/build/mjpc/tasks/quadruped/task_hill.xml')
model = mujoco.MjModel.from_xml_path(str(model_path))
data  = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)
print(f"nq={model.nq} nv={model.nv} nu={model.nu}")

x_ref = np.concatenate([data.qpos.copy(), np.zeros(model.nv)])
u_nom = data.qpos[7:19].copy()
print(f"Reference trunk height: {x_ref[2]:.3f}m")

u_min = np.array([-0.802851, -1.0472,  -2.69653] * 4)
u_max = np.array([ 0.802851,  4.18879, -0.916298] * 4)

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

def linearize_dynamics(model, data, u0, eps=1e-4):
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

# --- one-time linearization and Riccati solve at home pose ---
print("Linearizing at home pose...")
A0, B0, f0 = linearize_dynamics(model, data, u_nom)
print(f"cond(A)={np.linalg.cond(A0):.1f}")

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
print("TinyMPC initialized - Riccati cache fixed")

# --- renderer ---
renderer = mujoco.Renderer(model, 480, 640)
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
camera.trackbodyid = model.body('trunk').id
camera.distance = 1.5
camera.elevation = -20
camera.azimuth = 45

# --- MPC loop: NO re-linearization, fixed Riccati gains ---
frames, fps = [], 30
fell = False
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)
u_prev = u_nom.copy()
step = 0

print("Running MPC loop...")
while data.time < 30.0:
    x0 = get_state(data)
    prob.set_x0(x0)
    output = prob.solve()

    u = np.array(output['controls'])
    if u.ndim > 1:
        u = u[:, 0]
    u = np.clip(u, u_min, u_max)

    if step < 50:
        print(f"t={data.time:.3f} h={data.qpos[2]:.3f} u={np.round(u[:3],3)}")

    data.ctrl[:] = u
    u_prev = u.copy()
    mujoco.mj_step(model, data)
    step += 1

    if not np.isfinite(data.qpos).all():
        print(f"Unstable at t={data.time:.2f}s")
        break
    if data.qpos[2] < 0.15:
        fell = True
        print(f"Fell at t={data.time:.2f}s")
        break

    if len(frames) < data.time * fps:
        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render())

print(f"Final time: {data.time:.2f}s")
print(f"Final height: {data.qpos[2]:.3f}m")
print(f"Fell: {fell}")
imageio.mimsave("mpc_tinympc_quadruped.mp4", frames, fps=fps)
print("Saved mpc_tinympc_quadruped.mp4")

subprocess.run(["git", "-C", "/home/ahung2/trio-andrew", "add", "quadruped-hill-mpc/"], check=True)
subprocess.run(["git", "-C", "/home/ahung2/trio-andrew", "commit", "-m", "RAYA: static Riccati cache, no re-linearization"], check=True)
subprocess.run(["git", "-C", "/home/ahung2/trio-andrew", "push"], check=True)
print("Pushed to GitHub")
