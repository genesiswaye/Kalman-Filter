import numpy as np

# --- settings (same as simulate.py) ---
N = 200
speed = 0.5
turn = 2 * np.pi / N
odo_noise = 0.05
heading_bias = np.radians(0.2)
fix_every = 10
fix_noise = 1.5


def run_once(seed, Q=0.5):
    """Simulate one drive with the given random seed and return the errors."""
    rng = np.random.default_rng(seed)

    # truth
    headings = turn * np.arange(N)
    true_steps = np.column_stack([speed * np.cos(headings), speed * np.sin(headings)])
    true_path = np.vstack([[0, 0], np.cumsum(true_steps, axis=0)])

    # odometry
    odo_headings = headings + heading_bias * np.arange(N)
    odo_steps = np.column_stack([
        speed * np.cos(odo_headings),
        speed * np.sin(odo_headings),
    ]) + rng.normal(0, odo_noise, size=(N, 2))
    odo_path = np.vstack([[0, 0], np.cumsum(odo_steps, axis=0)])

    # fixes
    fix_idx = np.arange(fix_every, N + 1, fix_every)
    fixes = true_path[fix_idx] + rng.normal(0, fix_noise, size=(len(fix_idx), 2))

    # Kalman filter
    R = fix_noise ** 2
    fix_at = dict(zip(fix_idx, fixes))
    x_est = np.array([0.0, 0.0])
    P = 0.0
    path = [x_est.copy()]
    for k in range(N):
        x_est = x_est + odo_steps[k]
        P = P + Q
        if k + 1 in fix_at:
            K = P / (P + R)
            x_est = x_est + K * (fix_at[k + 1] - x_est)
            P = (1 - K) * P
        path.append(x_est.copy())
    kf_path = np.array(path)

    odo_error = np.linalg.norm(odo_path - true_path, axis=1)
    kf_error = np.linalg.norm(kf_path - true_path, axis=1)
    fix_error = np.linalg.norm(fixes - true_path[fix_idx], axis=1)

    return {
        "odo_avg": odo_error.mean(),
        "odo_final": odo_error[-1],
        "kf_avg": kf_error.mean(),
        "kf_final": kf_error[-1],
        "fix_avg": fix_error.mean(),
        "kf_at_fixes": kf_error[fix_idx].mean(),
        "kf_before_last_fix": kf_error[-2],
    }


# --- run 100 seeds ---
results = [run_once(s) for s in range(100)]

def summary(key):
    values = np.array([r[key] for r in results])
    return values.mean(), values.std()

print("Over 100 runs (mean ± standard deviation):")
for key, label in [
    ("odo_avg", "Odometry, average error"),
    ("odo_final", "Odometry, final error"),
    ("kf_avg", "Kalman filter, average error"),
    ("kf_final", "Kalman filter, final error"),
    ("fix_avg", "Fixes, average error"),
    ("kf_at_fixes", "Kalman filter at fix moments"),
    ("kf_before_last_fix", "Kalman filter, step before last fix"),
]:
    m, s = summary(key)
    print(f"  {label:32s} {m:5.2f} ± {s:4.2f} m")

wins = sum(r["kf_at_fixes"] < r["fix_avg"] for r in results)
print(f"Filter beat the fixes at fix moments in {wins} of 100 runs")


print("\nQ over 100 runs:")
for q in [0.01, 0.1, 0.5, 2.0]:
    r = [run_once(s, q) for s in range(100)]
    a = np.array([x["kf_avg"] for x in r])
    f = np.array([x["kf_final"] for x in r])
    print(f"  Q = {q}: average error {a.mean():.2f} ± {a.std():.2f} m, final error {f.mean():.2f} m")