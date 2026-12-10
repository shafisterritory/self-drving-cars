# ex02 — PID + Geometric Lateral Control (CARLA)

Low-level vehicle control in CARLA, decomposed into longitudinal and lateral
controllers.

## Files

| File | What it implements |
|------|--------------------|
| `pid.py` | PID longitudinal (velocity → throttle/brake) and PID lateral (cross-track error → steering), with derivative and anti-windup integral terms. |
| `purepursuit.py` | Pure-pursuit lateral controller with speed-dependent lookahead. |
| `stanley.py` | Stanley lateral controller (heading error + speed-scaled cross-track term). |
| `params.yaml` | Tuned gains for all three controllers. |

## Key techniques

- **Anti-windup integral** via a bounded error buffer (`deque(maxlen=10)`).
- **Signed cross-track error** using a 2D cross product (handles CARLA's left-handed frame).
- **Pure-pursuit**: `δ = atan2(2 L sin(α), L_d)` with `L_d = max(K_pp · v, L_min)`.
- **Stanley**: `δ = heading_error + atan2(k_cte · cte, v)`.

## Run

```bash
python main_control.py          # strategy selected in params.yaml (pid/pure-pursuit/stanley)
python main_record_trajectory.py
python evaluate_controller_performance.py
```

Requires a CARLA server and the course `sdc_course` package.
