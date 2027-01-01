import math

import pytest

from rocket_ppo.physics import (
    DEFAULT_CONFIG,
    RocketState,
    WindConfig,
    compute_wind,
    generate_eval_starts,
    step_physics,
)


def _make_state(**overrides) -> RocketState:
    defaults = dict(
        x=0.0,
        y=50.0,
        vx=0.0,
        vy=0.0,
        theta=0.0,
        omega=0.0,
        fuel=1.0,
        steps=0,
        t=0.0,
        thrust_ratio=0.0,
        gimbal_rad=0.0,
        a_thrust_x=0.0,
        a_wind=0.0,
        status="flying",
    )
    defaults.update(overrides)
    return RocketState(**defaults)


def test_freefall_gravity() -> None:
    state = _make_state(y=50.0, vy=0.0, fuel=1.0)
    wind = WindConfig()

    for _ in range(10):
        state = step_physics(state, thrust_cmd=-1.0, gimbal_cmd=0.0, wind=wind)

    assert state.steps == 10
    assert state.t == pytest.approx(0.2, abs=1e-9)
    assert state.vy == pytest.approx(-DEFAULT_CONFIG.g * 0.2, abs=1e-6)
    assert state.fuel == 1.0
    assert state.status == "flying"


def test_zero_fuel_clamps_thrust() -> None:
    state = _make_state(y=50.0, vy=-1.0, theta=math.radians(10.0), fuel=0.0)
    wind = WindConfig()

    next_state = step_physics(state, thrust_cmd=1.0, gimbal_cmd=0.8, wind=wind)

    assert next_state.thrust_ratio == 0.0
    assert next_state.fuel == 0.0
    assert next_state.a_thrust_x == 0.0
    assert next_state.vy == pytest.approx(-1.0 - DEFAULT_CONFIG.g * DEFAULT_CONFIG.dt, abs=1e-9)


def test_safe_landing_vs_partial_failure() -> None:
    wind = WindConfig()
    dt = DEFAULT_CONFIG.dt

    # Safe landing: touches y <= 0 inside pad with safe vx, vy, theta
    safe = _make_state(
        x=1.5,
        y=0.01,
        vx=0.5,
        vy=-1.2 + DEFAULT_CONFIG.g * dt,
        theta=math.radians(5.0),
    )
    landed = step_physics(safe, thrust_cmd=-1.0, gimbal_cmd=0.0, wind=wind)
    assert landed.status == "landed"

    # Excess tilt: |theta| > 10 deg -> crashed
    tilted = _make_state(
        x=1.5,
        y=0.01,
        vx=0.5,
        vy=-1.2 + DEFAULT_CONFIG.g * dt,
        theta=math.radians(15.0),
    )
    assert step_physics(tilted, thrust_cmd=-1.0, gimbal_cmd=0.0, wind=wind).status == "crashed"

    # Excess horizontal speed: |vx| > 1.5 -> crashed
    fast_vx = _make_state(
        x=1.5,
        y=0.01,
        vx=2.1,
        vy=-1.2 + DEFAULT_CONFIG.g * dt,
        theta=0.0,
    )
    assert step_physics(fast_vx, thrust_cmd=-1.0, gimbal_cmd=0.0, wind=wind).status == "crashed"

    # Outside pad radius: |x| > 2.5 -> crashed
    off_pad = _make_state(
        x=3.0,
        y=0.01,
        vx=0.0,
        vy=-1.2 + DEFAULT_CONFIG.g * dt,
        theta=0.0,
    )
    assert step_physics(off_pad, thrust_cmd=-1.0, gimbal_cmd=0.0, wind=wind).status == "crashed"

    # Excess vertical speed: |vy| > 2.0 -> crashed
    hard_vy = _make_state(
        x=0.0,
        y=0.01,
        vx=0.0,
        vy=-2.5 + DEFAULT_CONFIG.g * dt,
        theta=0.0,
    )
    assert step_physics(hard_vy, thrust_cmd=-1.0, gimbal_cmd=0.0, wind=wind).status == "crashed"


def test_out_of_bounds_timeout_and_terminal_noop() -> None:
    wind = WindConfig()

    oob_x = _make_state(x=35.1, y=50.0)
    assert step_physics(oob_x, thrust_cmd=-1.0, gimbal_cmd=0.0, wind=wind).status == "crashed"

    oob_y = _make_state(x=0.0, y=100.1, vy=1.0)
    assert step_physics(oob_y, thrust_cmd=1.0, gimbal_cmd=0.0, wind=wind).status == "crashed"

    oob_theta = _make_state(x=0.0, y=50.0, theta=math.radians(76.0))
    assert step_physics(oob_theta, thrust_cmd=-1.0, gimbal_cmd=0.0, wind=wind).status == "crashed"

    at_limit = _make_state(x=0.0, y=50.0, steps=DEFAULT_CONFIG.max_steps - 1)
    timed_out = step_physics(at_limit, thrust_cmd=-1.0, gimbal_cmd=0.0, wind=wind)
    assert timed_out.status == "timeout"
    assert timed_out.steps == DEFAULT_CONFIG.max_steps
    assert step_physics(timed_out, thrust_cmd=1.0, gimbal_cmd=0.5, wind=wind) == timed_out


def test_gimbal_torque_direction() -> None:
    wind = WindConfig()
    state = _make_state(y=50.0, theta=0.0, omega=0.0)
    next_state = step_physics(state, thrust_cmd=1.0, gimbal_cmd=1.0, wind=wind)
    assert next_state.gimbal_rad == pytest.approx(DEFAULT_CONFIG.max_gimbal_rad, abs=1e-9)
    assert next_state.a_thrust_x > 0.0
    assert next_state.omega < 0.0


def test_wind_gust_oscillates() -> None:
    wind = WindConfig(base_accel=0.5, gust_amp=1.2, gust_freq_hz=0.25, gust_phase=0.3)
    t = 1.25
    expected = 0.5 + 1.2 * math.sin(2.0 * math.pi * 0.25 * t + 0.3)
    assert compute_wind(t, wind) == pytest.approx(expected, abs=1e-9)

    state = _make_state(y=50.0, vx=0.0, t=t)
    next_state = step_physics(state, thrust_cmd=-1.0, gimbal_cmd=0.0, wind=wind)
    assert next_state.a_wind == pytest.approx(expected, abs=1e-9)
    assert next_state.vx == pytest.approx(expected * DEFAULT_CONFIG.dt, abs=1e-9)


def test_eval_starts_deterministic_bounds() -> None:
    starts_a = generate_eval_starts(seed=42, count=100)
    starts_b = generate_eval_starts(seed=42, count=100)

    assert len(starts_a) == 100
    assert starts_a == starts_b

    max_theta = math.radians(15.0)
    for s in starts_a:
        assert -15.0 <= s.x <= 15.0
        assert 45.0 <= s.y <= 70.0
        assert -2.5 <= s.vx <= 2.5
        assert -8.0 <= s.vy <= -2.0
        assert -max_theta <= s.theta <= max_theta
        assert -0.3 <= s.omega <= 0.3
        assert s.fuel == 1.0
        assert s.steps == 0
        assert s.t == 0.0
        assert s.status == "flying"
