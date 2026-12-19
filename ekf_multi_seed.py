import numpy as np
from ekf import run_once

results = [run_once(seed) for seed in range(100)]
keys = results[0].keys()

print(f"{'metric':22s} {'mean':>7s} {'std':>7s}")
for key in keys:
    values = np.array([r[key] for r in results])
    print(f"{key:22s} {values.mean():7.2f} {values.std():7.2f}")

wins = sum(r["ekfb_avg"] < r["kf_avg"] for r in results)
print(f"\nEKF + bias beat the KF on average error in {wins} of 100 runs")