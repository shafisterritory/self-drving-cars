# ex03 — Model-Predictive Control (iLQR)

Receding-horizon MPC that solves a nonlinear optimal control problem each step
with iterative LQR (iLQR) via the course `pyilqr` package.

## Files

| File | What it implements |
|------|--------------------|
| `mpc.py` | `ModelPredictiveController` — unicycle dynamics, path + velocity tracking costs, iLQR solve, warm start, steering mapping. |
| `params.yaml` | Tuned MPC weights (`Q`, `R`) and controller settings. |

## Key techniques

- **Unicycle dynamics** `[x, y, φ, v]` with controls `[dφ, dv]`.
- **Cost model** — `PolylineTrackingCost` (lateral path tracking) + `SetpointTrackingCost` (target velocity), plus quadratic input cost.
- **Warm start** — each solve reuses the previous optimal control sequence.
- **Steering recovery** — heading rate → steering angle via the bicycle relation `δ = atan2(L · dφ, v)`, with per-step steering-rate limiting.

## Run

```bash
python main_control.py                 # mpc (iLQR)
python evaluate_controller_performance.py
```

Requires a CARLA server and the course `sdc_course` + `pyilqr` packages.
