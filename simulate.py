import numpy as np
import matplotlib.pyplot as plt

# --- settings ---
N = 200               
speed = 0.5            
turn = 2 * np.pi / N   

# --- the true motion ---
headings = turn * np.arange(N)            
true_steps = np.column_stack([
    speed * np.cos(headings),             
    speed * np.sin(headings),             
])
true_path = np.vstack([[0, 0], np.cumsum(true_steps, axis=0)])   

# what the wheel sensors report (odometry)
rng =  np.random.default_rng(0)
odo_noise = 0.05
heading_bias = np.radians(0.2)

odo_headings = headings + heading_bias * np.arange(N)
odo_steps = np.column_stack([
    speed * np.cos(odo_headings),
    speed * np.sin(odo_headings),
]) + rng.normal(0, odo_noise, size=(N,2))
odo_path = np.vstack([[0,0], np.cumsum(odo_steps, axis=0)])

#how wrong is odometry
odo_error = np.linalg.norm(odo_path - true_path, axis=1)
print(f"Odometry: final error {odo_error[-1]:.2f}m, average error {odo_error.mean():.2f} m")

# position fixes: occasional noisy readings of the true position
fix_every = 10
fix_noise = 1.5
fix_idx = np.arange(fix_every, N + 1, fix_every)
fixes = true_path[fix_idx] + rng.normal(0, fix_noise, size=(len(fix_idx), 2))

fix_error = np.linalg.norm(fixes - true_path[fix_idx], axis=1)
print(f"Fixes: {len(fixes)} fixes, average error { fix_error.mean():.2f} m")

# Kalman filter, combining odometry and fixes
# --- Kalman filter as a function, so we can try different Q values ---
R = fix_noise ** 2
fix_at = dict(zip(fix_idx, fixes))

def run_filter(Q):
    x_est = np.array([0.0, 0.0])
    P = 0.0
    path = [x_est.copy()]
    for k in range(N):
        x_est = x_est + odo_steps[k]      # predict
        P = P + Q
        if k + 1 in fix_at:               # update
            z = fix_at[k + 1]
            K = P / (P + R)
            x_est = x_est + K * (z - x_est)
            P = (1 - K) * P
        path.append(x_est.copy())
    return np.array(path)

kf_path = run_filter(0.5)

for q in [0.01, 0.1, 0.5, 2.0]:
    e = np.linalg.norm(run_filter(q) - true_path, axis=1)
    print(f"Q = {q}: average error {e.mean():.2f} m, final error {e[-1]:.2f} m")
kf_error = np.linalg.norm(kf_path - true_path, axis=1)
print(f"kalman filter: final error {kf_error[-1]:.2f} m, average error {kf_error.mean():.2f} m")
print(f"At fix moments: filter {kf_error[fix_idx].mean():.2f} m vs fixes {fix_error.mean():.2f} m")




# Visualization
# plt.plot(true_path[:, 0], true_path[:,1], "k-", label="True path")
# plt.plot(odo_path[:, 0], odo_path[:,1], "r-", label="Odometry only")
# plt.plot(fixes[:, 0], fixes[:, 1], "o", color="gray", markersize=4, label="Position fixes")
# plt.plot(kf_path[:, 0], kf_path[:, 1], "b-", label="Kalman filter")
# plt.axis("equal")
# plt.legend()
# plt.title("step 4: Kalman filter")
# plt.savefig("step4_kalman.png", dpi=120)

# Final figure
import os
os.makedirs("results", exist_ok=True)

fig, (ax_map, ax_err) = plt.subplots(1, 2, figsize=(13, 5.5))

# left: the map
ax_map.plot(true_path[:, 0], true_path[:, 1], "k-", label="True path")
ax_map.plot(odo_path[:, 0], odo_path[:, 1], "r-", label="Odometry only")
ax_map.plot(fixes[:, 0], fixes[:, 1], "o", color="gray", markersize=4, label="Position fixes")
ax_map.plot(kf_path[:, 0], kf_path[:, 1], "b-", label="Kalman filter")
ax_map.set_aspect("equal")
ax_map.set_xlabel("x (m)")
ax_map.set_ylabel("y (m)")
ax_map.set_title("Simulated 100 m drive")
ax_map.legend(loc="center")

# right: error over time
steps = np.arange(N + 1)
ax_err.plot(steps, odo_error, "r-", label="Odometry only")
ax_err.plot(steps, kf_error, "b-", label="Kalman filter")
ax_err.plot(fix_idx, fix_error, "o", color="gray", markersize=4, label="Position fixes")
ax_err.set_xlabel("Step")
ax_err.set_ylabel("Distance from true position (m)")
ax_err.set_title("Position error over the drive")
ax_err.legend()

plt.tight_layout()
plt.savefig("results/kalman_summary.png", dpi=150)
print("Saved results/kalman_summary.png")
