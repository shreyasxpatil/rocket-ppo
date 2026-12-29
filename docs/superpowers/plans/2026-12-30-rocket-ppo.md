# `rocket-ppo` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `rocket-ppo` as a standalone isolated repository at `d:\Potfolio\rocket-ppo` containing a Python PPO reinforcement learning trainer for a 2D rocket lander and a zero-backend, 60 FPS dark-mode React/TypeScript/Canvas telemetry web application.

**Architecture:** Python (`uv`, PyTorch) implements the deterministic 2D rigid-body rocket physics engine, trains `9 → 64 → 64 → 2` PPO policies (`early`, `calm`, and domain-randomized `wind_adapted`), benchmarks them across 100 fixed starts under calm and crosswind conditions, and exports compact JSON artifacts (`models.json`, `training.json`, `golden_trajectory.json`). The React/TypeScript frontend mirrors the exact physics step and MLP forward pass client-side, verified by cross-language golden-trajectory parity tests.

**Tech Stack:** Python 3.13 (`uv`, `torch`, `numpy`, `pytest`, `ruff`), React 18, TypeScript, Vite, Tailwind CSS, Vitest, `@testing-library/react`, HTML5 Canvas.

**Spec:** `docs/superpowers/specs/2026-12-30-rocket-ppo-design.md`

## Global Constraints

- Isolated standalone Git repository at `d:\Potfolio\rocket-ppo` (`trainer/` and `web/` subprojects).
- Python `>=3.13` managed by `uv`, linted with `ruff`, tested with `pytest`.
- Physics constants: `g = 9.81 m/s²`, `dt = 0.02 s`, max episode steps `= 1000`, `T_max = 22.0 m/s²`, gimbal bounds `[-25°, +25°]`.
- Safe landing thresholds: `y <= 0` AND `|x| <= 2.5 m` AND `|vy| <= 2.0 m/s` AND `|vx| <= 1.5 m/s` AND `|theta| <= 10°`.
- Crash thresholds: `y <= 0` outside safe criteria, OR `|x| > 35 m`, OR `y > 100 m`, OR `|theta| > 75°`, OR `steps >= 1000`.
- Observation vector: exact 9 floats (`x/15`, `y/70`, `vx/15`, `vy/20`, `sin(theta)`, `cos(theta)`, `omega/3`, `fuel`, `imu_lat_disturbance`).
- Actor topology: exact `Linear(9, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 2) → Tanh`; deterministic JSON weights `< 200 KB` total.
- No runtime backend server, database, or fake/scripted flight paths.

## Review Focus

1. **Zero-fuel thrust request:** When `fuel <= 0`, commanding positive thrust (via policy or manual keyboard) must clamp `thrust_ratio = 0.0`, apply zero thrust acceleration/torque, and never let `fuel < 0`. (Tested in Task 2 & Task 5)
2. **Step-0 IMU lateral disturbance:** On episode reset (before prior velocity exists), `imu_lat_disturbance` must equal `0.0` with no division-by-zero or `NaN`. (Tested in Task 3 & Task 5)
3. **Python ↔ TypeScript floating-point parity:** Across a full golden trajectory (`dt = 0.02 s`, up to `1000` steps), TypeScript state, 9-dim observation, and MLP action must match Python within `< 1e-5`. (Tested in Task 5)
4. **Partial safe touchdown failure:** Touching `y <= 0` inside `|x| <= 2.5 m` with `|vy| <= 2.0 m/s` but excessive tilt (`|theta| > 10°`) or lateral slide (`|vx| > 1.5 m/s`) must terminate as `crashed`, never `landed`. (Tested in Task 2)
5. **UI thread responsiveness during 100-flight sweep:** Running `runEvaluationSuite` in `EvaluationLab` while switching policy or crosswind must not freeze rendering or leak stale async results into state. (Tested in Task 7)

---

### Task 1: Repository Scaffolding (`trainer/` & `web/` Toolchains)

**Files:**
- Create: `.gitignore`
- Create: `README.md`
- Create: `trainer/pyproject.toml`
- Create: `trainer/src/rocket_ppo/__init__.py`
- Create: `trainer/tests/test_smoke.py`
- Create: `web/package.json`
- Create: `web/tsconfig.json`
- Create: `web/vite.config.ts`
- Create: `web/index.html`
- Create: `web/src/index.css`
- Create: `web/src/App.tsx`
- Create: `web/src/App.test.tsx`

**Interfaces:**
- Consumes: Design spec in `docs/superpowers/specs/2026-12-30-rocket-ppo-design.md`.
- Produces: Working `uv` Python environment (`trainer/.venv`) with `torch`, `numpy`, `pytest`, `ruff`; working Vite + React + TypeScript + Tailwind + Vitest project (`web/`).

- [ ] **Step 1: Write failing smoke tests**

Create `trainer/tests/test_smoke.py`:
```python
def test_package_imports():
    import rocket_ppo

    assert rocket_ppo.__version__ == "0.1.0"
```
Create `web/src/App.test.tsx`:
```tsx
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import App from "./App";

describe("App", () => {
  it("renders MIDAD / ROCKET-PPO header", () => {
    render(<App />);
    expect(screen.getByText(/FLIGHT SIM \/ PPO/i)).toBeInTheDocument();
  });
});
```

- [ ] **Step 2: Run smoke tests to verify they fail before scaffolding**

Run in `trainer/`: `uv run pytest` (fails — no `pyproject.toml` / `rocket_ppo` yet)
Run in `web/`: `npm test -- --run` (fails — no `package.json` / `App.tsx` yet)

- [ ] **Step 3: Initialize `.gitignore`, `trainer/` (`uv`), and `web/` (Vite + React + TS + Tailwind v4 + Vitest)**

- `.gitignore`: standard Python (`.venv`, `__pycache__`, `.pytest_cache`, `.ruff_cache`, `checkpoints/`), Node (`node_modules`, `dist`), OS files.
- `trainer/pyproject.toml`: `name = "rocket-ppo"`, `requires-python = ">=3.13"`, dependencies `torch`, `numpy`; dev dependencies `pytest`, `ruff`; `[build-system]` hatchling with `packages = ["src/rocket_ppo"]`. Run `uv sync`.
- `trainer/src/rocket_ppo/__init__.py`: `__version__ = "0.1.0"`.
- `web/`: initialize React + TypeScript + Vite (`react`, `react-dom`, `lucide-react`) + dev deps (`tailwindcss`, `@tailwindcss/vite`, `vitest`, `jsdom`, `@testing-library/react`, `@testing-library/jest-dom`). Configure `vite.config.ts` with `test: { environment: "jsdom", setupFiles: "./src/testSetup.ts" }`.
- Minimal `web/src/App.tsx` rendering `"FLIGHT SIM / PPO"` header.

- [ ] **Step 4: Run smoke tests and linters to verify they pass**

Run:
- `cd d:\Potfolio\rocket-ppo\trainer && uv run pytest && uv run ruff check .` → Expected: `1 passed`, ruff clean.
- `cd d:\Potfolio\rocket-ppo\web && npm test -- --run && npm run build` → Expected: `1 passed`, Vite build succeeds.

- [ ] **Step 5: Commit**

```bash
git add .gitignore docs/ trainer/ web/ README.md
git commit -m "chore: scaffold isolated rocket-ppo trainer and web workspaces"
```

---

### Task 2: Deterministic 2D Rocket Physics (`trainer/src/rocket_ppo/physics.py`)

**Files:**
- Create: `trainer/src/rocket_ppo/physics.py`
- Test: `trainer/tests/test_physics.py`

**Interfaces:**
- Consumes: Spec §4.2 constants.
- Produces:
  - `RocketConfig` dataclass (`g=9.81`, `dt=0.02`, `max_steps=1000`, `mass=1.0`, `inertia=1.2`, `lever_arm=1.5`, `rot_damping=0.35`, `t_max=22.0`, `max_gimbal_rad=math.radians(25.0)`, `fuel_burn_rate=0.08`, `pad_radius=2.5`, `safe_vy=2.0`, `safe_vx=1.5`, `safe_theta_rad=math.radians(10.0)`, `bounds_x=35.0`, `bounds_y=100.0`, `bounds_theta_rad=math.radians(75.0)`)
  - `WindConfig` dataclass (`base_accel: float = 0.0`, `gust_amp: float = 0.0`, `gust_freq_hz: float = 0.25`, `gust_phase: float = 0.0`)
  - `RocketState` dataclass (`x`, `y`, `vx`, `vy`, `theta`, `omega`, `fuel`, `steps`, `t`, `thrust_ratio`, `gimbal_rad`, `a_thrust_x`, `a_wind`, `status`: `"flying" | "landed" | "crashed" | "timeout"`)
  - `compute_wind(t: float, wind: WindConfig) -> float`
  - `step_physics(state: RocketState, thrust_cmd: float, gimbal_cmd: float, wind: WindConfig, cfg: RocketConfig = DEFAULT_CONFIG) -> RocketState`
  - `generate_eval_starts(seed: int = 42, count: int = 100) -> list[RocketState]`

- [ ] **Step 1: Write failing physics unit tests (including Review Focus #1 and #4)**

In `trainer/tests/test_physics.py`:
- `test_freefall_gravity`: With `thrust_cmd=-1.0` (0% thrust) and `wind=0`, after `10` steps (`0.2s`), `vy` decreases by `g * 0.2` within `1e-6` and `fuel == 1.0`.
- `test_zero_fuel_clamps_thrust`: Starting with `fuel=0.0` and `thrust_cmd=1.0`, `next_state.thrust_ratio == 0.0`, `next_state.fuel == 0.0`, `next_state.a_thrust_x == 0.0`, and `vy` matches pure freefall.
- `test_safe_landing_vs_partial_failure`:
  - Touching `y <= 0` with `x=1.5`, `vy=-1.2`, `vx=0.5`, `theta=math.radians(5.0)` → `status == "landed"`.
  - Touching `y <= 0` with `x=1.5`, `vy=-1.2`, `vx=0.5`, `theta=math.radians(15.0)` (excess tilt) → `status == "crashed"`.
  - Touching `y <= 0` with `x=1.5`, `vy=-1.2`, `vx=2.1`, `theta=0.0` (excess horizontal speed) → `status == "crashed"`.
  - Touching `y <= 0` with `x=3.0` (outside `pad_radius=2.5`) → `status == "crashed"`.
- `test_wind_gust_oscillates`: `compute_wind` returns `base_accel + gust_amp * sin(2*pi*freq*t + phase)` and shifts `vx` laterally.
- `test_eval_starts_deterministic_bounds`: `generate_eval_starts(42, 100)` returns 100 reproducible states within `x in [-15, 15]`, `y in [45, 70]`, `vx in [-2.5, 2.5]`, `vy in [-8, -2]`, `|theta| <= 15°`, `|omega| <= 0.3`, `fuel == 1.0`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\Potfolio\rocket-ppo\trainer && uv run pytest tests/test_physics.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'rocket_ppo.physics'`).

- [ ] **Step 3: Implement `trainer/src/rocket_ppo/physics.py`**

Implement `RocketConfig`, `WindConfig`, `RocketState`, `compute_wind`, `step_physics` (semi-implicit Euler: map `thrust_cmd in [-1, 1]` to `thrust_ratio = (clip(thrust_cmd, -1, 1) + 1) * 0.5` or `0.0` if `fuel <= 0`, `gimbal_rad = clip(gimbal_cmd, -1, 1) * cfg.max_gimbal_rad`, compute `phi = theta + gimbal_rad`, `a_thrust_x`, `a_thrust_y`, `alpha = (-thrust_accel * sin(gimbal_rad) * lever_arm - rot_damping * omega) / inertia`, update `vx, vy, omega`, then `x, y, theta`, burn fuel clamped at `0.0`, check landing/crash/timeout conditions), and `generate_eval_starts` using `numpy.random.Generator(PCG64(seed))`.

- [ ] **Step 4: Run tests and ruff check**

Run: `cd d:\Potfolio\rocket-ppo\trainer && uv run pytest tests/test_physics.py -v && uv run ruff check .`
Expected: All 5 tests PASS, ruff clean.

- [ ] **Step 5: Commit**

```bash
git add trainer/src/rocket_ppo/physics.py trainer/tests/test_physics.py
git commit -m "feat(physics): add deterministic 2D rocket rigid-body simulator"
```

---

### Task 3: RL Environment, 9-Input IMU Observation & Reward Shaping (`trainer/src/rocket_ppo/env.py`)

**Files:**
- Create: `trainer/src/rocket_ppo/env.py`
- Test: `trainer/tests/test_env.py`

**Interfaces:**
- Consumes: `physics.py` (`RocketConfig`, `WindConfig`, `RocketState`, `step_physics`, `DEFAULT_CONFIG`).
- Produces:
  - `OBS_DIM = 9`, `ACT_DIM = 2`
  - `compute_observation(state: RocketState, prev_vx: float | None, prev_a_thrust_x: float, cfg: RocketConfig = DEFAULT_CONFIG) -> np.ndarray` (shape `(9,)`, `float32`)
  - `RocketLanderEnv` class with:
    - `reset(seed: int | None = None, initial_state: RocketState | None = None, wind: WindConfig | None = None) -> tuple[np.ndarray, dict]`
    - `step(action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]` (`terminated`, `truncated`, `info` with `"status"`, `"state"`, `"center_offset"`, `"landing_speed"`)

- [ ] **Step 1: Write failing env tests (including Review Focus #2)**

In `trainer/tests/test_env.py`:
- `test_reset_step0_imu_is_zero`: `obs, info = env.reset(seed=7)` yields `obs.shape == (9,)`, `obs.dtype == np.float32`, all finite, and `obs[8] == pytest.approx(0.0)`.
- `test_imu_detects_crosswind_acceleration`: Stepping with `WindConfig(base_accel=1.6)` yields `obs[8] == pytest.approx(1.6 / 9.81, abs=1e-4)` while `WindConfig(base_accel=0.0)` yields `obs[8] == pytest.approx(0.0, abs=1e-5)`.
- `test_terminal_rewards_landed_vs_crashed`: Approaching pad gently yields positive shaping; safe landing triggers `terminated=True` and `reward >= 100.0`; forced crash triggers `terminated=True` and `reward <= -90.0`.
- `test_timeout_sets_truncated`: Reaching `max_steps` sets `terminated=False, truncated=True`, `info["status"] == "timeout"`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\Potfolio\rocket-ppo\trainer && uv run pytest tests/test_env.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'rocket_ppo.env'`).

- [ ] **Step 3: Implement `trainer/src/rocket_ppo/env.py`**

Implement `compute_observation` matching the exact 9-element spec (`[x/15, y/70, vx/15, vy/20, sin(theta), cos(theta), omega/3, fuel, imu_lat_disturbance]`) and `RocketLanderEnv` with potential-based shaping (`Phi(s) = - (2.5 * hypot(x/15, y/70) + 1.5 * hypot(vx/10, vy/15) + 1.2 * abs(theta))`, `shaping = gamma * Phi(s') - Phi(s)`), fuel/gimbal efficiency penalties, and `+100 + 20 * fuel` terminal landing bonus / `-100` crash penalty. Also support domain-randomizing `wind` on `reset()` when configured with a `wind_sampler` callback for `wind_adapted` training.

- [ ] **Step 4: Run tests and ruff check**

Run: `cd d:\Potfolio\rocket-ppo\trainer && uv run pytest tests/test_env.py -v && uv run ruff check .`
Expected: All 4 tests PASS, ruff clean.

- [ ] **Step 5: Commit**

```bash
git add trainer/src/rocket_ppo/env.py trainer/tests/test_env.py
git commit -m "feat(env): add 9-dim IMU observation and shaped rocket lander env"
```

---

### Task 4: PyTorch PPO Trainer, Model Training & JSON Artifact Export

**Files:**
- Create: `trainer/src/rocket_ppo/ppo.py`
- Create: `trainer/src/rocket_ppo/evaluate.py`
- Create: `trainer/src/rocket_ppo/export.py`
- Create: `trainer/src/rocket_ppo/train.py`
- Test: `trainer/tests/test_ppo_export.py`
- Output Artifacts (committed into `web/src/data/`):
  - `web/src/data/models.json`
  - `web/src/data/training.json`
  - `web/src/data/golden_trajectory.json`

**Interfaces:**
- Consumes: `env.py` (`RocketLanderEnv`, `OBS_DIM`, `ACT_DIM`), `physics.py` (`WindConfig`, `generate_eval_starts`).
- Produces:
  - `ActorCritic(obs_dim=9, act_dim=2, hidden_dim=64)` in `ppo.py` with `act_deterministic(obs_tensor) -> np.ndarray` and `export_actor_dict() -> dict` (`layers: [{weights: number[][], bias: number[]}, ...]`)
  - `evaluate_policy(actor: ActorCritic, starts: list[RocketState], wind: WindConfig) -> EvalReport` in `evaluate.py`
  - `export_artifacts(models: dict[str, ActorCritic], training_history: dict, out_dir: Path) -> None` in `export.py`
  - CLI `uv run python -m rocket_ppo.train --out-dir ../web/src/data` producing `models.json`, `training.json`, `golden_trajectory.json`.

- [ ] **Step 1: Write failing unit & schema tests for PPO, evaluation, and export**

In `trainer/tests/test_ppo_export.py`:
- `test_actor_critic_shapes_and_export_schema`: `ActorCritic()` forward pass returns mean shape `(B, 2)` in `[-1, 1]`, value shape `(B, 1)`; `export_actor_dict()` produces exactly 3 layers: `(64, 9)`, `(64, 64)`, `(2, 64)` with biases `(64,)`, `(64,)`, `(2,)`.
- `test_export_artifacts_writes_valid_json_and_golden`: Exporting dummy models writes `models.json`, `training.json`, and `golden_trajectory.json` under `tmp_path` with `< 200 KB` total size, and `golden_trajectory.json` contains `initial_state`, `wind`, `steps` (`>= 10` entries each with `action`, `obs`, `next_state`).
- `test_ppo_single_update_reduces_or_runs_cleanly`: Running 1 tiny PPO update step on 2 parallel envs completes without `NaN` gradients or runtime errors.

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\Potfolio\rocket-ppo\trainer && uv run pytest tests/test_ppo_export.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `ppo.py`, `evaluate.py`, `export.py`, and `train.py`**

- `ppo.py`: Vectorized Python rollout buffer across `N` parallel `RocketLanderEnv` instances, GAE (`gamma=0.99`, `lam=0.95`), PPO clipped objective (`clip=0.2`), orthogonal layer initialization, Adam optimizer, learning-rate annealing.
- `train.py`: Trains:
  1. `calm` run (`wind = 0`): captures `early` checkpoint (~1k–3k episodes, target ~10–30% calm validation) and continues until `calm` achieves `>= 98/100` on `generate_eval_starts(42, 100)` in calm air (`0.0 m/s²`) and shows clear degradation under `0.8` / `1.6 m/s²` crosswind.
  2. `wind_adapted` run: domain-randomized `base_accel in [-1.8, +1.8] m/s²` + oscillating gusts `gust_amp in [0.0, 0.6] m/s²`, trained until achieving `>= 85/100` across `[0.0, 0.4, 0.8, 1.6] m/s²` crosswind tests.
- `evaluate.py`: Runs `100` deterministic starts for `[0.0, 0.4, 0.8, 1.6]` + oscillating gust (`base=0.8, amp=0.6`) for all 3 models, printing a clear summary table.
- `export.py`: Writes `web/src/data/models.json`, `web/src/data/training.json`, and `web/src/data/golden_trajectory.json` (recording a full deterministic flight of `wind_adapted` under `base_accel=0.8, gust_amp=0.4` so both physics + wind + IMU + MLP are exercised!).

- [ ] **Step 4: Run tests, then execute real PPO training & verify exported benchmark gates**

Run:
1. `cd d:\Potfolio\rocket-ppo\trainer && uv run pytest -v && uv run ruff check .` → Expected: PASS.
2. `cd d:\Potfolio\rocket-ppo\trainer && uv run python -m rocket_ppo.train --out-dir ../web/src/data` → Expected: Saves `models.json`, `training.json`, `golden_trajectory.json`; verify `calm` hits `>= 98/100` in calm air & degrades sharply at `1.6 m/s²`, while `wind_adapted` hits `>= 85/100` across `0.0–1.6 m/s²`. (Tune reward/steps if needed until both targets hold!)

- [ ] **Step 5: Commit**

```bash
git add trainer/ web/src/data/
git commit -m "feat(ppo): train early/calm/wind-adapted PPO policies and export JSON artifacts"
```

---

### Task 5: TypeScript Physics, MLP Inference & Cross-Language Parity (`web/src/sim/`)

**Files:**
- Create: `web/src/sim/types.ts`
- Create: `web/src/sim/physics.ts`
- Create: `web/src/sim/mlp.ts`
- Create: `web/src/sim/evaluate.ts`
- Test: `web/src/sim/sim.test.ts`

**Interfaces:**
- Consumes: `web/src/data/models.json`, `web/src/data/golden_trajectory.json`.
- Produces:
  - `RocketState`, `WindConfig`, `PolicyModel`, `LayerActivations`, `EvalTrialResult`, `EvalSummary` in `types.ts`
  - `DEFAULT_CONFIG`, `computeWind`, `stepPhysics`, `computeObservation`, `generateEvalStarts` in `physics.ts`
  - `forwardPolicy(model: PolicyModel, obs: number[]) -> { action: [number, number]; activations: LayerActivations }` in `mlp.ts`
  - `runSingleFlight(model: PolicyModel, initialState: RocketState, wind: WindConfig) -> { trail: {x:number,y:number}[]; finalState: RocketState; landingSpeed: number; centerOffset: number }` and `runEvaluationSuite(model: PolicyModel, wind: WindConfig, starts?: RocketState[]) -> EvalSummary` in `evaluate.ts`

- [ ] **Step 1: Write failing TypeScript parity & unit tests (including Review Focus #1, #2, #3)**

In `web/src/sim/sim.test.ts`:
- `matches Python golden_trajectory.json within 1e-5`: Loops every step in `golden_trajectory.json`, feeds `obs` into `forwardPolicy`, steps `stepPhysics`, and asserts `Math.abs(tsVal - pyVal) < 1e-5` for `x, y, vx, vy, theta, omega, fuel`, `obs[0..8]`, and `action[0..1]`.
- `zero-fuel clamps thrust to 0`: Asserts `fuel === 0` produces `thrustRatio === 0` and `fuel === 0` when `thrustCmd = 1`.
- `step-0 observation sets imu_lat_disturbance to 0`: Asserts `obs[8] === 0` on reset without `NaN`.
- `runEvaluationSuite executes 100 trials matching exported calm benchmark`: Runs `calm` policy at `0.0 m/s²` wind and verifies `trials.length === 100` and `successCount >= 98`.

- [ ] **Step 2: Run Vitest to verify tests fail**

Run: `cd d:\Potfolio\rocket-ppo\web && npm test -- --run`
Expected: FAIL (`Cannot find module './physics'`).

- [ ] **Step 3: Implement `types.ts`, `physics.ts`, `mlp.ts`, and `evaluate.ts`**

- Implement deterministic Mulberry32/PCG or export the exact 100 fixed starts inside `training.json` / `golden_trajectory.json` (using the exact exported 100 `eval_starts` guarantees 100% identical starting states between Python and TS!).
- Implement `stepPhysics` and `computeObservation` mirroring `physics.py` and `env.py` line-for-line.
- Implement `forwardPolicy` executing `tanh(W * x + b)` for layers 0, 1, 2 and returning `{ action, activations }` (`input[9]`, `hidden1[64]`, `hidden2[64]`, `output[2]`).

- [ ] **Step 4: Run Vitest to verify parity and evaluation tests pass**

Run: `cd d:\Potfolio\rocket-ppo\web && npm test -- --run`
Expected: All parity & unit tests PASS (`< 1e-5` diff against Python!).

- [ ] **Step 5: Commit**

```bash
git add web/src/sim/
git commit -m "feat(web-sim): add TypeScript physics mirror, MLP inference, and Python parity tests"
```

---

### Task 6: Live Flight Deck UI (`FlightCanvas`, `TelemetryHud`, `NetworkViz`, `ControlDeck`)

**Files:**
- Create: `web/src/components/FlightCanvas.tsx`
- Create: `web/src/components/TelemetryHud.tsx`
- Create: `web/src/components/NetworkViz.tsx`
- Create: `web/src/components/ControlDeck.tsx`
- Modify: `web/src/index.css`
- Modify: `web/src/App.tsx`
- Test: `web/src/components/FlightDeck.test.tsx`

**Interfaces:**
- Consumes: `sim/types.ts`, `sim/physics.ts`, `sim/mlp.ts`, `data/models.json`.
- Produces: Complete **Live Flight Deck** tab/view with 60 FPS animated 2D Canvas, HUD overlays, live `9 → 64 → 64 → 2` SVG network visualizer, policy switcher (`Early`, `Calm-Air`, `Wind-Adapted`, `Manual`), crosswind slider (`0.0–2.0 m/s²`), gust toggle, playback controls (`Launch New`, `Play/Pause`, `0.25x / 1x / 2x`), and Manual keyboard flight (`W`/`ArrowUp` thrust, `A`/`D` or `ArrowLeft`/`ArrowRight` gimbal).

- [ ] **Step 1: Write failing React component tests**

In `web/src/components/FlightDeck.test.tsx`:
- `renders policy selector, wind slider, and telemetry HUD readouts`: Renders `<App />`, verifies buttons `Early`, `Calm-Air`, `Wind-Adapted`, `Manual`, crosswind slider (`0` to `2.0`), and HUD labels (`POSITION`, `VELOCITY`, `TILT`, `FUEL`, `THRUST`, `GIMBAL`).
- `switches to Manual mode and displays keyboard hint`: Clicking `Manual` selects manual pilot mode and displays keybind instructions (`W / ↑`, `A / D`).
- `renders 9-64-64-2 neural network visualization`: Verifies `Input 9`, `Hidden 1`, `Hidden 2`, `Output 2` labels render in `NetworkViz`.

- [ ] **Step 2: Run Vitest to verify tests fail**

Run: `cd d:\Potfolio\rocket-ppo\web && npm test -- --run`
Expected: FAIL.

- [ ] **Step 3: Implement `index.css` theme tokens and the 4 Flight Deck components + `App.tsx` wiring**

- Styling: `#050810` space background, subtle coordinate grid + stars, `#2dd4bf` glowing cyan/teal landing pad & safe status, `#f97316` orange thrust flame & active alerts, `#ef4444` red crash state, monospace tabular numerals (`tabular-nums`).
- `FlightCanvas.tsx`: Renders coordinate axes (`-20..+20 m`, `0..75 m`), glowing circular/perspective pad (`±2.5 m`), wind vector particles scaled by `a_wind(t)`, rocket body rotated by `theta`, gimbaled nozzle + flickering thrust plume scaled by `thrustRatio`, and faded trajectory trail. Runs fixed `dt = 0.02s` accumulator inside `requestAnimationFrame` scaled by speed multiplier.
- `NetworkViz.tsx`: Crisp SVG displaying `9` input nodes, `64` (downsampled/grid or full compact nodes) hidden1, `64` hidden2, and `2` output nodes colored/sized by real-time activation from `forwardPolicy`.
- `TelemetryHud.tsx` & `ControlDeck.tsx`: Clean mission-control sidebar & HUD corner badges.

- [ ] **Step 4: Run Vitest and Vite production build**

Run: `cd d:\Potfolio\rocket-ppo\web && npm test -- --run && npm run build`
Expected: PASS and clean production build.

- [ ] **Step 5: Commit**

```bash
git add web/src/
git commit -m "feat(ui): build aerospace Flight Deck canvas, telemetry HUD, and live network visualizer"
```

---

### Task 7: Evaluation Lab, Documentation & End-to-End Verification

**Files:**
- Create: `web/src/components/EvaluationLab.tsx`
- Modify: `web/src/App.tsx`
- Modify: `README.md`
- Test: `web/src/components/EvaluationLab.test.tsx`

**Interfaces:**
- Consumes: `sim/evaluate.ts` (`runEvaluationSuite`), `data/models.json`, `data/training.json`.
- Produces: **Evaluation Lab** view with async-chunked `100`-trial `10×10` grid runner (cancel-safe via run ID so rapid policy/wind switching never applies stale results — Review Focus #5), trajectory fan SVG chart (`0–70 m` vs `-15..+15 m`), crosswind comparison bars (`0.0`, `0.4`, `0.8`, `1.6 m/s²` for `Calm-Air` vs `Wind-Adapted`), and training validation curve from `training.json`.

- [ ] **Step 1: Write failing Evaluation Lab tests (including Review Focus #5)**

In `web/src/components/EvaluationLab.test.tsx`:
- `switches to Evaluation Lab and displays 10x10 grid and crosswind comparison`: Clicks `Evaluation Lab` tab, verifies `100` grid cells and crosswind stress chart (`0.0`, `0.4`, `0.8`, `1.6 m/s²`) render.
- `runs 100-flight benchmark on demand without stale race condition`: Clicks `Run 100-Flight Benchmark`, triggers wind/policy change before completion, and asserts final displayed count matches the latest selection (`100` trials).

- [ ] **Step 2: Run Vitest to verify tests fail**

Run: `cd d:\Potfolio\rocket-ppo\web && npm test -- --run`
Expected: FAIL.

- [ ] **Step 3: Implement `EvaluationLab.tsx`, wire tab navigation in `App.tsx`, and write root `README.md`**

- `EvaluationLab.tsx`: Chunked execution (e.g. `10` flights per `requestAnimationFrame` / `setTimeout(0)` batch with `runIdRef` cancellation guard) so the `10×10` grid visibly fills in smoothly over ~150ms without blocking UI interactions; displays `SUCCESSFUL LANDINGS: X / 100`, trajectory fan SVG plot, crosswind comparison chart, and training curve.
- `README.md`: Explains the project, architecture (`trainer/` + `web/`), how to reproduce PPO training with `uv`, how to run the parity/unit test suites, and how to run/deploy the Vite frontend.

- [ ] **Step 4: Run full verification suite across both Python and TypeScript**

Run:
- `cd d:\Potfolio\rocket-ppo\trainer && uv run pytest -v && uv run ruff check .`
- `cd d:\Potfolio\rocket-ppo\web && npm test -- --run && npm run build`
Expected: Zero warnings/errors, all Python & TypeScript tests pass, clean Vite production bundle.

- [ ] **Step 5: Commit**

```bash
git add web/ README.md
git commit -m "feat(eval-lab): add 10x10 benchmark runner, trajectory fan charts, and docs"
```
