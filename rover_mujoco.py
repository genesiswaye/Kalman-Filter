import os
os.environ.setdefault("MUJOCO_GL", "egl")    # offscreen rendering in WSL

import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from ekf import (simulate, move, predict, update, predict_b, update_b,
                 FIX_NOISE, Q_KF)

XML = """
<mujoco model="rover_replay">
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".35 .28 .22" rgb2=".42 .34 .27"
             width="512" height="512"/>
    <material name="ground" texture="grid" texrepeat="20 20"/>
  </asset>
  <worldbody>
    <light pos="0 16 40" dir="0 0 -1" diffuse="1 1 1"/>
    <geom type="plane" size="60 60 0.1" pos="0 16 0" material="ground"/>
    <camera name="top" pos="0 16 42" fovy="50"/>
    <body name="rover" pos="0 0 0.4">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      <geom name="chassis" type="box" size="1.4 0.9 0.4" rgba="1 1 1 1" contype="0" conaffinity="0"/>
      <geom type="box" size="0.35 0.35 0.15" pos="1.2 0 0.45" rgba="1 1 1 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""

# name, rover colour, uses fixes?
METHODS = [
    ("Odometry only",                 [0.6, 0.6, 0.6, 1], False),
    ("Kalman filter (position only)", [0.2, 0.75, 0.3, 1], True),
    ("EKF (position + heading)",      [0.6, 0.3, 0.85, 1], True),
    ("EKF + bias estimation",         [1.0, 0.55, 0.1, 1], True),
]


def compute_paths(seed=0):
    """Each method's path as (x, y, heading) per step, on the same simulated drive."""
    true_states, odometry, fixes = simulate(seed)

    odo = [np.zeros(3)]
    for d, dth in odometry:
        odo.append(move(odo[-1], d, dth))

    pos, heading, P_kf = np.zeros(2), 0.0, 0.01
    kf = [np.zeros(3)]
    for k, (d, dth) in enumerate(odometry, start=1):
        pos = pos + d * np.array([np.cos(heading), np.sin(heading)])
        heading += dth
        P_kf += Q_KF
        if k in fixes:
            K = P_kf / (P_kf + FIX_NOISE**2)
            pos = pos + K * (fixes[k] - pos)
            P_kf = (1 - K) * P_kf
        kf.append(np.array([pos[0], pos[1], heading]))

    state, P = np.zeros(3), np.diag([0.01, 0.01, np.deg2rad(0.5)**2])
    ekf = [state.copy()]
    for k, (d, dth) in enumerate(odometry, start=1):
        state, P = predict(state, P, d, dth)
        if k in fixes:
            state, P = update(state, P, fixes[k])
        ekf.append(state.copy())

    state, P = np.zeros(4), np.diag([0.01, 0.01, np.deg2rad(0.5)**2, np.deg2rad(0.5)**2])
    ekfb = [state[:3].copy()]
    for k, (d, dth) in enumerate(odometry, start=1):
        state, P = predict_b(state, P, d, dth)
        if k in fixes:
            state, P = update_b(state, P, fixes[k])
        ekfb.append(state[:3].copy())

    paths = [np.array(p) for p in (odo, kf, ekf, ekfb)]
    return true_states, paths, fixes


def add_dot(scene, xy, radius, rgba):
    """Draw a small sphere on the ground (extra geometry, not part of the model)."""
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0, 0]), np.array([xy[0], xy[1], 0.05]),
        np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    scene.ngeom += 1


def label(frame, line1, line2):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 1280, 90], fill=(20, 20, 20))
    draw.text((20, 10), line1, fill=(255, 255, 255), font=ImageFont.load_default(size=36))
    draw.text((20, 55), line2, fill=(200, 200, 200), font=ImageFont.load_default(size=26))
    return np.array(img)


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=1280)

    true_states, paths, fixes = compute_paths(seed=0)
    frames = []

    for (name, colour, uses_fixes), path in zip(METHODS, paths):
        model.geom("chassis").rgba[:] = colour
        errors = np.linalg.norm(path[:, :2] - true_states[:, :2], axis=1)

        for k in range(0, len(path), 2):              # every 2nd step keeps the video short
            data.joint("x").qpos[0] = path[k, 0]
            data.joint("y").qpos[0] = path[k, 1]
            data.joint("yaw").qpos[0] = path[k, 2]
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera="top")
            for p in true_states:                      # true path: white dotted circle
                add_dot(renderer.scene, p, 0.12, [1, 1, 1, 0.8])
            if uses_fixes:                             # fixes received so far
                for step, z in fixes.items():
                    if step <= k:
                        add_dot(renderer.scene, z, 0.35, [0.15, 0.15, 0.15, 1])
            for p in path[:k + 1]:                     # this method's trail
                add_dot(renderer.scene, p, 0.18, colour)

            frame = renderer.render()
            frames.append(label(frame, name,
                                f"step {k}   error now {errors[k]:.1f} m   "
                                f"average so far {errors[:k + 1].mean():.1f} m"))

        frames.extend([frames[-1]] * 25)               # pause 1 s at the end of each run

    imageio.mimsave("results/rover_ekf.mp4", frames, fps=25)
    small = [np.array(Image.fromarray(f).resize((640, 360))) for f in frames[::2]]
    imageio.mimsave("results/rover_ekf.gif", small, duration=0.08, loop=0)
    print(f"saved results/rover_ekf.mp4 and results/rover_ekf.gif ({len(frames)} frames)")