import numpy as np
import matplotlib.pyplot as plt

# settings (same as the Kalman filter)
N_STEPS = 200
STEP = 0.5                          # metres per step
TRUE_TURN = 2 * np.pi / N_STEPS     # radians per step, so 200 steps make one full circle
ODO_D_NOISE = 0.05                  # noise on distance (m)
HEADING_BIAS = np.deg2rad(0.2)      # constant bias on each turn
ODO_TURN_NOISE = np.deg2rad(0.1)    # small random noise on each turn
FIX_EVERY = 10
FIX_NOISE = 1.5                     # position fix noise (m)


def move(state, d, dtheta):
    x, y, theta = state
    return np.array([
        x + d * np.cos(theta),
        y + d * np.sin(theta),
        theta + dtheta,
    ])

def jacobian_F(state, d):
    _, _, theta = state
    return np.array([
        [1.0, 0.0, -d * np.sin(theta)],
        [0.0, 1.0,  d * np.cos(theta)],
        [0.0, 0.0,  1.0],
    ])


# how much uncertainty each step adds
Q = np.diag([0.05**2, 0.05**2, np.deg2rad(0.3)**2])


def predict(state, P, d, dtheta):
    F = jacobian_F(state, d)          # tangent at the old estimate
    state = move(state, d, dtheta)    # the real motion model
    P = F @ P @ F.T + Q               # same as the KF's P + Q, but stretched by F
    return state, P
H = np.array([[1.0, 0.0, 0.0],      # a fix measures x ...
              [0.0, 1.0, 0.0]])     # and y but not theta
R = np.eye(2) * FIX_NOISE**2        # how noisy a fix is


def update(state, P, z):
    innovation = z - H @ state              # how far the fix is from where we think we are
    S = H @ P @ H.T + R                     # total uncertainty of that difference
    K = P @ H.T @ np.linalg.inv(S)          # Kalman gain, a 3x2 matrix
    state = state + K @ innovation          # corrects x, y and theta
    P = (np.eye(3) - K @ H) @ P             # uncertainty shrinks
    return state, P

# ---------- EKF with heading bias as a 4th state: (x, y, theta, b) ----------
def move_b(state, d, dtheta):
    x, y, theta, b = state
    return np.array([
        x + d * np.cos(theta),
        y + d * np.sin(theta),
        theta + dtheta - b,      # remove the estimated bias
        b,                       # bias assumed constant
    ])


def jacobian_F_b(state, d):
    _, _, theta, _ = state
    return np.array([
        [1.0, 0.0, -d * np.sin(theta),  0.0],
        [0.0, 1.0,  d * np.cos(theta),  0.0],
        [0.0, 0.0,  1.0,               -1.0],   # more bias means less turn
        [0.0, 0.0,  0.0,                1.0],
    ])


Q_B = np.diag([0.05**2, 0.05**2, ODO_TURN_NOISE**2, np.deg2rad(0.005)**2])
H_B = np.array([[1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0]])


def predict_b(state, P, d, dtheta):
    F = jacobian_F_b(state, d)
    state = move_b(state, d, dtheta)
    P = F @ P @ F.T + Q_B
    return state, P


def update_b(state, P, z):
    innovation = z - H_B @ state
    S = H_B @ P @ H_B.T + R
    K = P @ H_B.T @ np.linalg.inv(S)
    state = state + K @ innovation
    P = (np.eye(4) - K @ H_B) @ P
    return state, P

def simulate(seed=0):
    rng = np.random.default_rng(seed)

    true_states = [np.array([0.0, 0.0, 0.0])]   # start at origin, facing +x
    odometry = []                               # (d, dtheta) the wheels report
    fixes = {}                                  # step -> noisy (x, y)

    for k in range(1, N_STEPS + 1):
        true_states.append(move(true_states[-1], STEP, TRUE_TURN))

        # what odometry reports: noisy distance, biased + noisy turn
        d_meas = STEP + rng.normal(0, ODO_D_NOISE)
        dtheta_meas = TRUE_TURN + HEADING_BIAS + rng.normal(0, ODO_TURN_NOISE)
        odometry.append((d_meas, dtheta_meas))

        # a position fix every 10 steps
        if k % FIX_EVERY == 0:
            fixes[k] = true_states[-1][:2] + rng.normal(0, FIX_NOISE, size=2)

    return np.array(true_states), odometry, fixes


Q_KF = 0.5   # your tuned KF value


def run_once(seed=0, plot=False):
    true_states, odometry, fixes = simulate(seed)
    n = len(true_states)

    # 1. odometry only
    odo = [np.array([0.0, 0.0, 0.0])]
    for d, dth in odometry:
        odo.append(move(odo[-1], d, dth))
    odo = np.array(odo)

    # 2. old KF: position only, heading taken straight from odometry
    kf_pos, kf_heading, P_kf = np.zeros(2), 0.0, 0.01
    kf = [kf_pos.copy()]
    for k, (d, dth) in enumerate(odometry, start=1):
        kf_pos = kf_pos + d * np.array([np.cos(kf_heading), np.sin(kf_heading)])
        kf_heading += dth
        P_kf += Q_KF
        if k in fixes:
            K = P_kf / (P_kf + FIX_NOISE**2)
            kf_pos = kf_pos + K * (fixes[k] - kf_pos)
            P_kf = (1 - K) * P_kf
        kf.append(kf_pos.copy())
    kf = np.array(kf)

    # 3. EKF: position AND heading
    state = np.array([0.0, 0.0, 0.0])
    P = np.diag([0.01, 0.01, np.deg2rad(0.5)**2])
    ekf = [state.copy()]
    for k, (d, dth) in enumerate(odometry, start=1):
        state, P = predict(state, P, d, dth)
        if k in fixes:
            state, P = update(state, P, fixes[k])
        ekf.append(state.copy())
    ekf = np.array(ekf)
        # 4. EKF with bias state
    state = np.array([0.0, 0.0, 0.0, 0.0])                 # starts believing bias = 0
    P = np.diag([0.01, 0.01, np.deg2rad(0.5)**2, np.deg2rad(0.5)**2])
    ekfb = [state.copy()]
    for k, (d, dth) in enumerate(odometry, start=1):
        state, P = predict_b(state, P, d, dth)
        if k in fixes:
            state, P = update_b(state, P, fixes[k])
        ekfb.append(state.copy())
    ekfb = np.array(ekfb)

    # errors
    def pos_err(est):
        return np.linalg.norm(est[:, :2] - true_states[:, :2], axis=1)

    odo_err, kf_err, ekf_err = pos_err(odo), pos_err(kf), pos_err(ekf)
    odo_head_err = np.rad2deg(abs(odo[-1, 2] - true_states[-1, 2]))
    ekf_head_err = np.rad2deg(abs(ekf[-1, 2] - true_states[-1, 2]))
    ekfb_err = pos_err(ekfb)
    ekfb_head_err = np.rad2deg(abs(ekfb[-1, 2] - true_states[-1, 2]))

    result = {
        "odo_avg": odo_err.mean(), "odo_final": odo_err[-1],
        "kf_avg": kf_err.mean(), "kf_final": kf_err[-1],
        "ekf_avg": ekf_err.mean(), "ekf_final": ekf_err[-1],
        "odo_heading_final": odo_head_err, "ekf_heading_final": ekf_head_err,
        "ekfb_avg": ekfb_err.mean(), "ekfb_final": ekfb_err[-1],
        "ekfb_heading_final": ekfb_head_err,
        "bias_estimate_deg": np.rad2deg(ekfb[-1, 3]),
    }

    if plot:
        fix_xy = np.array(list(fixes.values()))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
        ax1.plot(true_states[:, 0], true_states[:, 1], "k", label="true path")
        ax1.plot(odo[:, 0], odo[:, 1], label="odometry only")
        ax1.plot(kf[:, 0], kf[:, 1], label="KF (position only)")
        ax1.plot(ekf[:, 0], ekf[:, 1], label="EKF (position + heading)")
        ax1.scatter(fix_xy[:, 0], fix_xy[:, 1], s=10, c="grey", label="fixes")
        ax1.plot(ekfb[:, 0], ekfb[:, 1], label="EKF + bias")
        ax1.axis("equal"); ax1.legend(); ax1.set_title("Paths")
        ax2.plot(odo_err, label="odometry only")
        ax2.plot(kf_err, label="KF")
        ax2.plot(ekf_err, label="EKF")
        ax2.set_xlabel("step"); ax2.set_ylabel("position error (m)")
        ax2.plot(ekfb_err, label="EKF + bias")
        ax2.legend(); ax2.set_title("Position error over time")
        plt.tight_layout()
        plt.savefig("results/ekf_summary.png", dpi=150)

    return result


if __name__ == "__main__":
    r = run_once(seed=0, plot=True)
    for key, value in r.items():
        print(f"{key:20s} {value:6.2f}")