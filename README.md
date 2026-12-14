# Kalman Filter for Rover Localization

A Kalman filter that estimates a simulated rover's position by combining drifting wheel odometry with occasional noisy position fixes.

![Kalman filter summary](results/kalman_summary.png)

## Headline results

A simulated rover drives a 100 m loop (200 steps of 0.5 m). I ran the simulation 100 times with different random noise and report the mean ± standard deviation over those runs.

| Method | Average error | Error at end of drive |
|---|---|---|
| Odometry only | 5.68 ± 0.21 m | 9.96 ± 0.72 m |
| Position fixes only (20 per drive) | 1.90 ± 0.20 m, but only every 10 steps | – |
| **Kalman filter** | **1.91 ± 0.23 m, at every step** | **1.72 ± 0.90 m** |

- The filter cuts the average error of odometry to about a third, and stops the error from building up.
- At the moments when a fix arrives, the filter is closer to the truth than the fix itself (1.56 ± 0.19 m against 1.90 ± 0.20 m). This held in 99 of the 100 runs.
- The figure above shows one of these runs (seed 0).

## The problem

A rover has two ways of knowing where it is, and both are flawed.

**Wheel odometry** counts how far the wheels turned. It is smooth, but every step adds a small error, and the errors pile up. In this simulation the rover also thinks it turns 0.2° more than it really does each step, like a wheel slipping on sand. By the end of the loop, odometry is about 10 m off.

**Position fixes** are occasional readings of where the rover actually is, such as recognising a known landmark. Every fix can be off by quite a bit (here, about 1.5 m in x and in y), but the errors do not add up. Each fix is independent of the last. They also only arrive every 10 steps, so between fixes the rover would have no idea where it is.

The two fail in opposite ways, so each covers the other's weakness.

## How the filter works

The filter keeps a best guess of the position and a number, **P**, for how unsure it is about that guess. Every step it does two things:

1. **Predict.** Move the guess by what odometry reports, and add **Q** to P. Uncertainty grows, because odometry drifts.
2. **Update** (only when a fix arrives). Compute the gain **K = P / (P + R)**, where **R** is how noisy the fixes are, then move the guess part of the way towards the fix and shrink P.

K decides how far to move. If P is very big, and the fixes are not too noisy, K is close to 1 and the filter jumps nearly all the way to the fix. If R is very big, K is close to 0 and the fix is mostly ignored. The filter trusts whichever source is less uncertain at that moment.

This shows on the map as a sawtooth. Between fixes the blue line drifts alongside odometry, and each time a fix arrives it jumps back towards the grey dot.

## Choosing Q

R is known, because the fix noise was set in the simulation. Q has to be chosen. A small Q tells the filter to trust odometry, and a big Q tells it to trust the fixes. Over 100 runs:

| Q | Average error | Error at end |
|---|---|---|
| 0.01 | 3.91 ± 0.21 m | 7.34 m |
| 0.1 | 2.34 ± 0.27 m | 3.13 m |
| **0.5 (used)** | **1.91 ± 0.23 m** | **1.72 m** |
| 2.0 | 1.93 ± 0.20 m | 1.86 m |

The error falls as Q grows, then levels off between 0.5 and 2.0. A big Q works well here because this odometry is quite bad. With better odometry, a smaller Q would be better.

## Limitations

- **Everything is simulated.** I chose the noise levels myself, which is what makes it possible to measure the error exactly. Real sensors are messier.
- **Q was chosen by looking at the true path,** which a real rover cannot do. In practice Q is estimated from how the sensors behave.
- **The error at the end of the drive flatters the filter.** It is measured just after the last fix arrives, so it catches the filter right after a correction. One step earlier, the filter is on average 4.08 m off, against 1.72 m just after the fix. The average error over the whole drive is the fairer measure.
- **Early in the drive, the filter is worse than odometry.** Before odometry has drifted, the filter still pulls itself towards noisy fixes, because Q is the same at every step.
- **The filter does not know about the turning bias.** It treats it as random noise. This is why the drift between fixes gets larger towards the end of the drive.

## Next steps

1. **Extended Kalman filter (in progress).** Track the rover's heading as well as its position, so the turning bias can be estimated and corrected.
2. **A MuJoCo rover.** Replace the simulated data with a wheeled robot simulated in MuJoCo, computing odometry from its wheels.
3. **Fusion with visual odometry.** Use my [visual odometry pipeline](https://github.com/genesiswaye/vo-pipeline) as another sensor in the filter, so camera, wheels and position fixes work together.

## Running it

Requires Python 3.

```bash
python -m venv venv
source venv/bin/activate          # Linux, macOS or WSL
# venv\Scripts\Activate.ps1      # Windows PowerShell
pip install -r requirements.txt
python simulate.py         # one run (seed 0): prints its errors and saves results/kalman_summary.png
python multiple_seed.py    # 100 runs: prints the mean ± standard deviation used in the tables above
```

The random seeds are fixed, so the numbers above are reproduced exactly.
