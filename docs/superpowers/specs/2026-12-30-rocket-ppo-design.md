# Design Spec: `rocket-ppo` — 2D AI Rocket Lander (PPO Trainer & Interactive Telemetry HUD)

**Date:** 2026-12-30  
**Status:** Ready for Approval  
**Target Repo:** `d:\Potfolio\rocket-ppo` (standalone isolated Git repository)  
**Project Size:** Full project (`trainer/` Python RL package + `web/` React/TypeScript/Canvas frontend)  
**Selected Approach:** Approach 1 — Python PPO Offline Trainer → Client-Side TypeScript Simulator & JSON Weights

---

## 1. Intent & Why

Build **Portfolio Project #2** as a standalone, showcase-grade Reinforcement Learning and simulation engineering project inspired by the MIDAD `FLIGHT SIM / PPO` rocket-landing showcase:

1. **Zero-Dataset Experience Generation:** Demonstrate how an agent learns continuous aerospace control from scratch inside a deterministic 2D rigid-body physics simulator via trial and error (`Observe → Act → Reward`).
2. **Scientific Stress Testing & Solution:** Reproduce the exact generalization failure shown in the reference reel—a calm-air policy achieving near-`100%` landings in calm air that collapses under increasing lateral crosswinds (`0.4 → 0.8 → 1.6 m/s²`)—and go one step further by training a **Wind-Adapted** policy using domain randomization + IMU disturbance sensing to solve the crosswind challenge.
3. **Interactive Mission-Control Product:** Package the trained models in a zero-backend, 60 FPS dark-mode aerospace telemetry web app so anyone visiting the portfolio can test policies, drag crosswind sliders live, fly manually, inspect neural network activations, and run `100`-flight `10×10` evaluation sweeps directly in the browser.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Deterministic 2D Rocket Physics (`Python` & `TypeScript`):** Identical rigid-body integration (`dt = 0.02s`, gravity `9.81 m/s²`, bounded thrust, gimbal/torque attitude dynamics, finite fuel, pad touchdown tolerances, constant and oscillating crosswind).
- **Cross-Language Parity Verification:** Export a deterministic golden trajectory fixture from Python and verify bit-close numerical parity in TypeScript tests (`pytest` + `vitest`) so the browser executes the exact physics the PPO agent was trained on.
- **Real PyTorch PPO Training Pipeline (`trainer/`):** Train and save reproducible checkpoints for:
  1. `early` — under-trained checkpoint (~1k–3k flights; lands too fast / unstable, illustrating early RL behavior).
  2. `calm` — converged calm-air policy (`0 m/s²` training wind; ~100% calm-air success, degrades across `0.4 / 0.8 / 1.6 m/s²` crosswinds).
  3. `wind_adapted` — converged domain-randomized policy trained against constant and sinusoidal/gusty crosswinds (maintains high landing rate under `0.4–1.6 m/s²` crosswinds).
- **Compact `9 → 64 → 64 → 2` MLP Export:** Export normalized weights, biases, observation scaling constants, training validation curves, and benchmark metrics to `web/src/data/` JSON files (`< 200 KB` total).
- **Aerospace Telemetry HUD (`web/`):**
  - Live 2D Canvas rocket simulation (starfield/grid backdrop, glowing cyan/teal landing pad, variable thrust plume, gimbal indicator, wind particles, trajectory trail).
  - Real-time HUD telemetry (`Position x/y`, `Velocity vx/vy`, `Tilt °`, `Fuel %`, `Thrust %`, `Gimbal °`, `Center Offset m`, `Landing Speed m/s`).
  - Real-time `9 → 64 → 64 → 2` neural-network node & edge activation visualizer.
  - Interactive controls: Policy selector (`Early`, `Calm-Air`, `Wind-Adapted`, `Manual Keyboard`), Crosswind slider (`0.0–2.0 m/s²`), Gust Wave toggle, Random/Custom Spawn, Play/Pause/Step/Speed (`0.25x`, `1x`, `2x`).
  - Evaluation Lab view: Live `100`-trial `10×10` teal/red pass-fail matrix, trajectory fan overlay (`0–70 m` height vs `-15..+15 m` offset), crosswind degradation chart (`Calm` vs `Wind-Adapted`), and training validation curve.

### Non-Goals
- No 3D WebGL/Three.js rendering or 6-DOF orbital mechanics.
- No live in-browser RL training or backpropagation.
- No runtime Python backend server, WebSocket service, database, or authentication.

### Anti-Goals
- **No fake/scripted flight paths:** Every displayed trajectory and `10×10` evaluation score in the app must be produced by running real neural-network weights through the physics engine.
- **No slow or blocking browser UI:** Running `100` full evaluation episodes on demand must not freeze the UI thread.
- **No messy coupling:** The repo must be completely isolated at `d:\Potfolio\rocket-ppo` with its own `.git`, Python `uv` environment, and Node/Vite workspace.

---

## 3. Approaches Considered

1. **Approach 1: Python Offline PPO Trainer + Client-Side TypeScript Simulator & JSON Weights *(Selected)***
   - Python trains PPO policies and exports JSON weights + golden parity fixtures; React/TypeScript runs the identical physics and tiny `9-64-64-2` forward pass in-browser at 60 FPS.
   - *Why chosen:* Zero backend hosting cost, deploys statically to Vercel with zero cold-starts, instant 60 FPS physics and fast `100`-trial sweeps, while keeping real PyTorch RL training and testing in Python.
2. **Approach 2: Python FastAPI + WebSocket Simulation Server + React Client *(Rejected)***
   - Server runs both training and live frame-by-frame simulation over WebSockets.
   - *Why rejected:* Requires an always-on Python server for the live portfolio demo, adds latency/jitter to 60 FPS animations, and complicates free-tier deployment.

---

## 4. Technical Architecture & Design Decisions

### 4.1 Repository Layout (`d:\Potfolio\rocket-ppo`)
*(Builder call: isolated standalone repo matching the clean `uv` + React/TS conventions of `d:\Potfolio\apiscope`.)*

```text
rocket-ppo/
├── .gitignore
├── README.md
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-12-30-rocket-ppo-design.md
├── trainer/                      # Python 3.13 + uv package
│   ├── pyproject.toml
│   ├── uv.lock
│   ├── src/rocket_ppo/
│   │   ├── physics.py            # Deterministic 2D rocket rigid-body sim
│   │   ├── env.py                # Gymnasium-compatible RL environment + reward shaping
│   │   ├── ppo.py                # PyTorch PPO (9->64->64->2 actor + critic)
│   │   ├── train.py              # CLI to train early, calm, and wind_adapted policies
│   │   ├── evaluate.py           # 100-trial calm & crosswind benchmark suite
│   │   └── export.py             # Exports JSON weights, curves, and golden_trajectory.json
│   └── tests/
│       ├── test_physics.py
│       ├── test_env.py
│       └── test_export.py
└── web/                          # React + TypeScript + Vite + Tailwind
    ├── package.json
    ├── vite.config.ts
    ├── tsconfig.json
    ├── index.html
    └── src/
        ├── sim/
        │   ├── physics.ts        # Exact mirror of physics.py
        │   ├── mlp.ts            # Pure-TS 9->64->64->2 forward pass + activation capture
        │   ├── evaluate.ts       # Deterministic 100-start suite runner
        │   └── physics.test.ts   # Vitest parity test against golden_trajectory.json
        ├── data/
        │   ├── models.json       # Exported early / calm / wind_adapted weights
        │   ├── training.json     # Training curve & pre-run reference metrics
        │   └── golden_trajectory.json
        ├── components/
        │   ├── FlightCanvas.tsx  # 2D HTML5 Canvas renderer (rocket, flame, pad, wind, trails)
        │   ├── TelemetryHud.tsx  # Position, velocity, tilt, fuel, thrust, gimbal, offset
        │   ├── NetworkViz.tsx    # Live 9->64->64->2 activation diagram
        │   ├── ControlDeck.tsx   # Policy tabs, crosswind slider, gust toggle, playback, manual
        │   └── EvaluationLab.tsx # 10x10 grid, trajectory fan chart, crosswind comparison
        └── App.tsx
```

### 4.2 Physics Model (`physics.py` & `physics.ts`)
- **Coordinate System:** `x` horizontal (`m`, pad centered at `0`), `y` vertical altitude above pad (`m`, `y = 0` is ground/pad surface, positive up). Angle `theta` (`rad`, `0` = upright, positive = tilted clockwise/right).
- **Constants & Physical Bounds:**
  - Gravity: `g = 9.81 m/s²`
  - Timestep: `dt = 0.02 s` (`50 Hz`), max episode steps `= 1000` (`20 s`)
  - Dry mass + fuel dynamics (or normalized mass `m = 1.0`, moment of inertia `I`, rocket height/lever arm `L`, max main thrust acceleration `T_max = 22.0 m/s²` so thrust-to-weight > 2.2)
  - Control outputs (clipped to `[-1, 1]`):
    - `u_thrust` mapped to `thrust_ratio in [0, 1]` (`0` when `fuel <= 0`)
    - `u_gimbal` mapped to gimbal angle `delta in [-25°, +25°]` (stored in radians, displayed in degrees)
  - Thrust force vector in world frame:
    - Rocket body thrust angle: `phi = theta + delta`
    - `a_thrust_x = (T / m) * sin(phi)`
    - `a_thrust_y = (T / m) * cos(phi)`
  - Angular acceleration:
    - Gimbal torque proportional to `-T * sin(delta) * lever_arm / I` plus light aerodynamic/rotational damping `-k_d * omega`
  - Crosswind model:
    - Constant or time-varying lateral acceleration `a_wind(t)` added to `ax` (`ax = a_thrust_x + a_wind(t)`).
    - In gust mode: `a_wind(t) = wind_base + wind_amp * sin(2 * pi * freq * t + phase)`.
  - Fuel consumption: `fuel -= fuel_burn_rate * thrust_ratio * dt`, clamped at `0`.
- **Spawn Distribution (Initial States):**
  - `x0 in [-15.0, +15.0] m`
  - `y0 in [45.0, 70.0] m`
  - `vx0 in [-2.5, +2.5] m/s`, `vy0 in [-8.0, -2.0] m/s`
  - `theta0 in [-15°, +15°]`, `omega0 in [-0.3, +0.3] rad/s`
  - `fuel0 = 1.0` (`100%`)
  - Fixed-seed `100`-start evaluation suite generated deterministically and shared across Python & TypeScript.
- **Termination & Safe Landing Criteria:**
  - **Safe Landing:** `y <= 0` AND `|x| <= 2.5 m` (pad radius) AND `|vy| <= 2.0 m/s` AND `|vx| <= 1.5 m/s` AND `|theta| <= 10°`.
  - **Crash / Out-of-Bounds:** `y <= 0` without meeting safe landing criteria, OR `|x| > 35 m`, OR `y > 100 m`, OR `|theta| > 75°`, OR timeout (`steps >= 1000`).

### 4.3 Observation Vector (9 Inputs), Policy (`9 → 64 → 64 → 2`), and Wind Adaptation
- **Shared 9-Input Observation Vector** (used across all three policies so the `9 → 64 → 64 → 2` architecture stays identical):
  1. `x / 15.0`
  2. `y / 70.0`
  3. `vx / 15.0`
  4. `vy / 20.0`
  5. `sin(theta)`
  6. `cos(theta)`
  7. `omega / 3.0`
  8. `fuel` (`0.0` to `1.0`)
  9. `imu_lat_disturbance`: estimated lateral external acceleration `(vx_t - vx_{t-1}) / dt - prev_a_thrust_x`, normalized by `9.81` (equals `0.0` on step 0 and in calm air; physically realistic IMU residual that reveals crosswind without cheating with a wind oracle).
- **Neural Network Architecture:**
  - Actor MLP: `Linear(9, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 2) → Tanh` (mean actions in `[-1, 1]`; deterministic inference uses the mean directly).
  - Critic MLP (training only, not exported): `Linear(9, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 1)`.
  - Every exported model includes `{ weights, biases, obs_scale, metadata }` in `models.json`.

### 4.4 Reward Design & Training Curriculum
- **Potential-Based Shaping + Terminal Bonus:**
  - Distance & velocity potential shaping toward `(x=0, y=0, vx=0, vy=0, theta=0)` so closer, slower, upright approach gives positive progress delta each step.
  - Small penalties for excessive tilt (`|theta|`), angular velocity (`|omega|`), gimbal jitter, and fuel burn (`thrust_ratio`).
  - Terminal rewards: `+100` (plus fuel/precision bonus up to `+20`) for safe landing; `-100` for crash/out-of-bounds.
- **Training Runs:**
  - **PPO** (clip `0.2`, GAE `lambda = 0.95`, `gamma = 0.99`, vectorized parallel environments for fast rollout collection).
  - **`early` checkpoint:** Saved early in training (target ~10–25% validation success, landing too fast / missing pad).
  - **`calm` policy:** Trained with `a_wind = 0` until validation success across `160` validation episodes reaches `>= 98%` (target `100 / 100` on calm test suite, and calibrated/verified to show severe degradation at `0.8` and `1.6 m/s²` crosswind).
  - **`wind_adapted` policy:** Trained with domain randomization (`a_wind_base` sampled from `[-1.8, +1.8] m/s²` + oscillating gusts) until validation success reaches `>= 90%` across randomized wind episodes.

### 4.5 Telemetry HUD & Design System (`web/`)
- **Visual Direction:** Deep-space dark mode (`#050810` background, `#0b1120` glass panels, `#1e293b` borders, `#2dd4bf` cyan/teal success & pad glow, `#f97316` orange thrust & active warnings, `#ef4444` red failure states, monospace tabular numerals for all HUD readouts).
- **Layout (Two Focused Views / Tabs or Split Workspace):**
  1. **Live Flight Deck:**
     - Center/Left: Interactive 2D Flight Canvas with rocket sprite/vector body, articulating engine nozzle, thrust particles, glowing circular/perspective landing pad, wind streamlines, and subtle telemetry overlays (`Position`, `Velocity`, `Tilt`, `Fuel`, `Thrust %`, `Gimbal °`, `Center Offset`).
     - Right Sidebar: Policy switcher (`Early`, `Calm-Air`, `Wind-Adapted`, `Manual`), Crosswind slider (`0.0–2.0 m/s²`) + Gust Waveform toggle, Playback controls (`Launch New`, `Play/Pause`, `0.25x / 1x / 2x`), and Live `9 → 64 → 64 → 2` Neural Network Visualizer (showing input values, hidden node intensity, and output bars).
  2. **Evaluation Lab:**
     - "Run 100-Flight Benchmark" button (runs all `100` fixed starts in browser against selected policy + wind setting and renders the animated `10×10` teal/red grid).
     - Trajectory Fan Plot (`Altitude 0–70 m` vs `Horizontal Offset -15..+15 m` for all 100 flights).
     - Crosswind Stress Comparison (`0.0`, `0.4`, `0.8`, `1.6 m/s²` comparing `Calm-Air` vs `Wind-Adapted`).
     - Training Progress Chart (validation success across training flights).

---

## 5. What Is Left to the Builder (Implementation Plan Phase)

- Exact PPO hyperparameters (`lr`, rollout length, minibatch size, entropy coefficient, reward weights) tuned until `calm` achieves `>= 98/100` in calm air, shows strong degradation at `0.8–1.6 m/s²` crosswind, and `wind_adapted` achieves `>= 85/100` across `0.0–1.6 m/s²` crosswind.
- Exact visual styling details (SVG/Canvas rocket drawing, particle count, responsive mobile layout, chart library or custom SVG charts).
- Specific Vitest unit tests and `pytest` cases beyond the required physics parity test, export schema test, and evaluation harness test.
