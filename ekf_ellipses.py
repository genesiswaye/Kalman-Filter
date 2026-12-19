import numpy as np
import matplotlib.pyplot as plt
from ekf import simulate, predict


def ellipse_points(mean_xy, P_xy, n_sigma=2, n=100):
    """Points on the n-sigma uncertainty ellipse of a 2x2 covariance."""
    vals, vecs = np.linalg.eigh(P_xy)                 # ellipse axes = eigenvectors
    angles = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(angles), np.sin(angles)])
    shape = vecs @ np.diag(n_sigma * np.sqrt(vals)) @ circle
    return mean_xy[:, None] + shape


true_states, odometry, _ = simulate(seed=0)

state = np.array([0.0, 0.0, 0.0])
P = np.diag([0.01, 0.01, np.deg2rad(0.5)**2])   # start almost certain
path = [state.copy()]

plt.figure(figsize=(7, 7))
for k, (d, dth) in enumerate(odometry[:50], start=1):   # predict only, no fixes
    state, P = predict(state, P, d, dth)
    path.append(state.copy())
    if k % 10 == 0:
        pts = ellipse_points(state[:2], P[:2, :2])
        plt.plot(pts[0], pts[1], "r-", lw=1)

path = np.array(path)
plt.plot(true_states[:51, 0], true_states[:51, 1], label="true path")
plt.plot(path[:, 0], path[:, 1], label="EKF predict only")
plt.plot([], [], "r-", label="2-sigma ellipse every 10 steps")
plt.axis("equal")
plt.legend()
plt.title("How uncertainty grows with no fixes")
plt.savefig("results/ekf_step2_ellipses.png", dpi=150)
print("saved results/ekf_step2_ellipses.png")