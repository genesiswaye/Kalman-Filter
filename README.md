# Kalman and Extended Kalman Filters for Rover Localization

Filters that estimate a simulated rover's position by combining drifting wheel odometry with occasional noisy position fixes. It starts with a linear Kalman filter and builds up to an extended Kalman filter (EKF) that also estimates the rover's heading and the bias in its turning.

![Rover replay in MuJoCo](results/rover_ekf.gif)

*One drive (seed 0), replayed in MuJoCo. The white dots are the true path and the grey dots are position fixes. The same rover runs four times: odometry only, Kalman filter, EKF, and EKF with bias estimation.*

## Headline results

A simulated rover drives a 100 m loop (200 steps of 0.5 m). I ran the simulation 100 times with different random noise and report the mean ± standard deviation over those runs.

| Method | Average position error | Heading error at end |
|---|---|---|
| Odometry only | 5.66 ± 0.26 m | 40.0 ± 1.4° |
| Kalman filter (position only) | 1.93 ± 0.24 m | not estimated |
| EKF (position and heading) | 2.31 ± 0.22 m | 14.7 ± 1.8° |
| **EKF with bias estimation** | **0.83 ± 0.25 m** | **2.2 ± 1.6°** |

- The EKF with bias estimation beat the Kalman filter on average error in **100 of 100 runs**, and cut its error by more than half.
- It was never told the turning bias. It estimated it as **0.20 ± 0.02°** per step from position fixes alone, against a true value of 0.20°.
- The plain EKF did **worse** than the simple Kalman filter. Adding heading to the model only helped once the model also included the bias. See [What the EKF taught me](#what-the-ekf-taught-me).

![EKF comparison](results/ekf_summary.png)

## The problem

A rover has two ways of knowing where it is, and both are flawed.

**Wheel odometry** measures how far the rover drove and how much it turned each step. It is smooth, but every step adds a small error, and the errors pile up. In this simulation the rover also thinks it turns 0.2° more than it really does each step, like a wheel slipping on sand. After one loop its heading is 40° off and it is about 10 m from where it thinks it is.

**Position fixes** are occasional readings of where the rover actually is, such as recognising a known landmark. Every fix can be off by quite a bit (here, about 1.5 m in x and in y), but the errors do not add up. Each fix is independent of the last. They also only arrive every 10 steps, and they measure position only, never heading.

The two fail in opposite ways, so each covers the other's weakness.

## 1. Kalman filter (position only)

The filter keeps a best guess of the position and a number, **P**, for how unsure it is about that guess. Every step it does two things:

1. **Predict.** Move the guess by what odometry reports, and add **Q** to P. Uncertainty grows, because odometry drifts.
2. **Update** (only when a fix arrives). Compute the gain **K = P / (P + R)**, where **R** is how noisy the fixes are, then move the guess part of the way towards the fix and shrink P.

K decides how far to move. If P is very big, and the fixes are not too noisy, K is close to 1 and the filter jumps nearly all the way to the fix. If R is very big, K is close to 0 and the fix is mostly ignored. The filter trusts whichever source is less uncertain at that moment.

This filter cannot fix the heading. It takes the heading straight from odometry, so between fixes it keeps drifting in the same direction, and each fix pulls it back. On the map this shows as a sawtooth.

### Choosing Q

R is known, because the fix noise was set in the simulation. Q has to be chosen. A small Q tells the filter to trust odometry, and a big Q tells it to trust the fixes. Over 100 runs of the first version of the simulation (`simulate.py`):

| Q | Average error | Error at end |
|---|---|---|
| 0.01 | 3.91 ± 0.21 m | 7.34 m |
| 0.1 | 2.34 ± 0.27 m | 3.13 m |
| **0.5 (used)** | **1.91 ± 0.23 m** | **1.72 m** |
| 2.0 | 1.93 ± 0.20 m | 1.86 m |

The error falls as Q grows, then levels off between 0.5 and 2.0. A big Q works well here because this odometry is quite bad.

## 2. Extended Kalman filter (position and heading)

The EKF's state is the rover's position **and heading**, (x, y, θ). Moving forward now depends on the heading:

```
x_new = x + d·cos(θ)
y_new = y + d·sin(θ)
θ_new = θ + dθ
```

A Kalman filter only works with straight-line relationships, and cos θ and sin θ are curves. The EKF moves its best guess with the real curved model, but for the uncertainty it replaces the curve with its tangent line at the current guess. That tangent is the Jacobian **F**, and the uncertainty update **P + Q** becomes **F P Fᵀ + Q**.

The Jacobian also shows how heading error behaves. A small heading error pushes the rover **sideways** off its path, not forwards or backwards. The uncertainty ellipses below grow across the path, not along it.

![Uncertainty ellipses](results/ekf_step2_ellipses.png)

Position fixes never measure heading, but the EKF still corrects it. The filter learns that a wrong heading pushes the position off in a predictable direction, so when a fix shows the position is off, it corrects the heading too.

## 3. EKF with bias estimation

The plain EKF assumes the turning errors are random. They are not: the bias pushes the same way every step. So the bias becomes a fourth state, **b**, and the model subtracts it from what odometry reports:

```
θ_new = θ + dθ_measured − b
b_new = b
```

The filter starts believing the bias is zero and works it out from the position fixes.

## What the EKF taught me

The plain EKF did worse than the simple Kalman filter, even though it models more. Its model said the turning errors were small and random, so it trusted its own heading too much and each fix only nudged it a little. The ellipse plot shows this too: after about 30 steps, the true path lies outside the filter's 2-sigma uncertainty, so the filter was overconfident. The simple Kalman filter, with a large Q, barely trusted its prediction and jumped towards every fix, which was crude but worked against a constant bias.

Once the bias was in the model, the EKF became both smooth and accurate. **A more complex filter only helps if its model matches the real error.**

## Limitations

- **Everything is simulated.** I chose the noise levels myself, which is what makes it possible to measure the error exactly. Real sensors are messier.
- **Q was chosen by looking at the true path,** which a real rover cannot do. In practice Q is estimated from how the sensors behave.
- **The bias is constant here.** Real biases change slowly with temperature, terrain and wear. The filter allows only a tiny drift in b, so it would adapt slowly to a bias that changes.
- **The MuJoCo video is a replay.** The paths come from the Python simulation and MuJoCo only draws them. The rover is not yet driven by simulated physics.
- **The end-of-drive error flatters the filters.** The last step has a fix, so it catches each filter right after a correction. The average error over the whole drive is the fairer measure.

## Next steps

1. **A physics-simulated rover.** Drive a wheeled rover in MuJoCo and compute odometry from its wheel encoders, so the errors come from the simulation instead of being chosen by me.
2. **Fusion with visual odometry.** Use my [visual odometry pipeline](https://github.com/genesiswaye/vo-pipeline) as another sensor in the EKF, so camera, wheels and position fixes work together.

## Running it

Requires Python 3.

```bash
python -m venv venv
source venv/bin/activate          # Linux, macOS or WSL
# venv\Scripts\Activate.ps1      # Windows PowerShell
pip install -r requirements.txt

python simulate.py           # saves results/kalman_summary.png
python multiple_seed.py      # Kalman filter, 100 runs, and the Q table
python ekf.py                # saves results/ekf_summary.png
python ekf_ellipses.py       # saves results/ekf_step2_ellipses.png
python ekf_multi_seed.py     # all four methods, 100 runs: the headline table
python rover_mujoco.py       # MuJoCo replay, saves results/rover_ekf.mp4 and the gif
```

On WSL or a machine without a display, MuJoCo renders offscreen with `MUJOCO_GL=egl` (set inside `rover_mujoco.py`). If that fails, try `MUJOCO_GL=osmesa`.

The random seeds are fixed, so the numbers above are reproduced exactly.

# smaller GIF for the README (ffmpeg comes with imageio[ffmpeg]):
# ffmpeg -i results/rover_ekf.mp4 -vf "fps=12,scale=560:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer" results/rover_ekf.gif