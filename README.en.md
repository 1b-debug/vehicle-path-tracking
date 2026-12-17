# Vehicle path tracking under steering delay

[中文](README.md)

How much does predicting the actuator queue help? At 7.5 m/s with 0.40 s of delay, propagating pending commands before LQR feedback reduced lateral RMSE from **2.640 to 0.061 m**. At 0.20 s, Pure Pursuit got worse, from **0.113 to 0.207 m**. These are paired simulations on one known sine path with exact delay and plant parameters.

![Paired steering results with separate y-axis scales](results/control-v1/paired.svg)

[Protocol](experiments/control-study.md) · [Implementation](predictive.py) · [48 cases and traces](results/control-v1/) · [Math and limitations](docs/steering.md)

Constant 7.5 m/s, 0.40 s delay, uncompensated → compensated. Elapsed time covers the first crossing of stations 8–72 m. Command timing is for the compensated arm.

| Controller | RMSE (m) | Time (s) | Saturated (%) | CPU P50/P95 (ms) |
|---|---:|---:|---:|---:|
| Pure Pursuit | 1.539 → 0.207 | 9.93 → 8.51 | 48.9 → 0 | 0.355 / 0.617 |
| Stanley | 1.075 → 0.216 | 9.47 → 8.39 | 48.9 → 0 | 0.311 / 0.420 |
| LQR | 2.640 → 0.061 | 11.52 → 8.57 | 86.8 → 0 | 5.928 / 7.978 |
| MPC | 2.701 → 0.062 | 11.58 → 8.57 | 86.7 → 0 | 9.739 / 11.338 |

All 48 cases finished. One of 11,304 commands missed its deadline. At 8.70 s the constant-speed zero-delay uncompensated MPC call took 62.90 ms and fell back to Pure Pursuit. Its RMSE of 0.0651 m versus 0.0641 m with compensation reflects timing variation. CPU cost and modeled actuator delay are separate. No tire slip, localization error, collisions or hardware tests.

The error $e=(e_y,e_\psi)$ contains signed lateral offset and heading error. LQR computes $u=\mathrm{clip}(f-Ke,\pm27^\circ)$ with curvature feedforward $f$. MPC constrains steering throughout a 16-step horizon. Each trial samples 641 equally spaced stations from 8 to 72 m on first forward passage. Lower error, elapsed time, saturation and CPU cost are preferable subject to completion.

Run at the root of a Git clone in a fresh Python 3.11 environment with one BLAS thread. Verify 48 stored traces, simulate eight constant-speed cases at 0.40 s delay with quick mode, then rerun all 48. Choose new output directories for each run. The recorded run took about 51 s on Windows x64, i7-14650HX CPU. Computer load affects deadlines and fallback trajectories.

```bash
python -m pip install -r requirements-control.txt
python verify_control.py
python -m ruff check .
python -m pytest -q
python compare_control.py results/quick --quick
python compare_control.py results/reproduction
```

The previous Pure Pursuit study compared constant speed with curvature planning at 0.40 s delay. RMSE went from 1.539 to 0.984 m as traversal time rose from 9.93 to 13.13 s. [Historical replay](results/speed-plan/replay.html) · [Baseline and references](README.md)

The project implements vehicle dynamics, Riccati iteration, MPC objective and constraints, queue compensation and simulation. OSQP solves the QP. Codex implemented, ran, verified and documented this study under the owner's research scope and acceptance criteria. [Sources and rights](LICENSE.md)

Run historical commands below only in a disposable clone using the installed environment. They regenerate the speed plan, speed and curvature matrix, and original geometric [replay](results/replay.html). No external dataset is required. See [Pure Pursuit](https://www.ri.cmu.edu/publications/implementation-of-the-pure-pursuit-path-tracking-algorithm/) and [Stanley metadata](https://api.crossref.org/works/10.1002/rob.20147).

```bash
python -m unittest discover -s tests -v
python run_speed_plan.py
python run_matrix.py
python simulate.py --steps 25 --output results/smoke
python simulate.py
```
