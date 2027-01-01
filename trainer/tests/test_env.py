import math

import numpy as np
import pytest

from rocket_ppo.env import ACT_DIM, OBS_DIM, RocketLanderEnv, compute_observation
from rocket_ppo.physics import DEFAULT_CONFIG, RocketState, WindConfig


def test_constants_and_observation_mapping() -> None:
    assert OBS_DIM == 9
    assert ACT_DIM == 2

    state = RocketState(
        x=7.5,
        y=35.0,
        vx=-3.0,
        vy=10.0,
        theta=0.4,
        omega=-1.5,
        fuel=0.6,
        a_thrust_x=1.2,
    )
    obs = compute_observation(state, prev_vx=None, prev_a_thrust_x=0.0)
    assert obs.shape == (9,)
    assert obs.dtype == np.float32
    assert obs[0] == pytest.approx(7.5 / 15.0, abs=1e-6)
    assert obs[1] == pytest.approx(35.0 / 70.0, abs=1e-6)
    assert obs[2] == pytest.approx(-3.0 / 15.0, abs=1e-6)
    assert obs[3] == pytest.approx(10.0 / 20.0, abs=1e-6)
    assert obs[4] == pytest.approx(math.sin(0.4), abs=1e-6)
    assert obs[5] == pytest.approx(math.cos(0.4), abs=1e-6)
    assert obs[6] == pytest.approx(-1.5 / 3.0, abs=1e-6)
    assert obs[7] == pytest.approx(0.6, abs=1e-6)
    assert obs[8] == pytest.approx(0.0, abs=1e-6)


def test_reset_step0_imu_is_zero() -> None:
    env = RocketLanderEnv()
    obs, info = env.reset(seed=7)

    assert obs.shape == (9,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert obs[8] == pytest.approx(0.0, abs=1e-6)
    assert info["status"] == "flying"
    assert isinstance(info["state"], RocketState)
    assert info["center_offset"] == pytest.approx(abs(info["state"].x))
    assert info["landing_speed"] == pytest.approx(
        math.hypot(info["state"].vx, info["state"].vy)
    )


def test_imu_detects_crosswind_acceleration() -> None:
    env = RocketLanderEnv()
    start = RocketState(x=0.0, y=50.0, vx=1.0, vy=-2.0, theta=math.radians(8.0), omega=0.0)

    # Windy air with active thrust and gimbal: IMU residual must still equal wind / g
    env.reset(initial_state=start, wind=WindConfig(base_accel=1.6))
    obs_wind, _, terminated, truncated, _ = env.step(np.array([0.7, 0.5], dtype=np.float32))
    assert not terminated
    assert not truncated
    assert obs_wind[8] == pytest.approx(1.6 / DEFAULT_CONFIG.g, abs=1e-4)

    # Calm air with active thrust and gimbal: IMU residual must be 0.0
    env.reset(initial_state=start, wind=WindConfig(base_accel=0.0))
    obs_calm, _, _, _, _ = env.step(np.array([0.7, 0.5], dtype=np.float32))
    assert obs_calm[8] == pytest.approx(0.0, abs=1e-5)


def test_terminal_rewards_landed_vs_crashed() -> None:
    env = RocketLanderEnv()
    dt = DEFAULT_CONFIG.dt

    # Gentle braking approach toward the pad yields positive shaping reward
    approach = RocketState(x=0.0, y=20.0, vx=0.0, vy=-3.0, theta=0.0, omega=0.0, fuel=1.0)
    env.reset(initial_state=approach, wind=WindConfig())
    _, approach_reward, terminated, truncated, info = env.step(
        np.array([0.4, 0.0], dtype=np.float32)
    )
    assert not terminated
    assert not truncated
    assert info["status"] == "flying"
    assert approach_reward > 0.0

    # Safe landing triggers terminated=True and reward >= 100.0
    safe = RocketState(
        x=0.5,
        y=0.01,
        vx=0.2,
        vy=-1.0 + DEFAULT_CONFIG.g * dt,
        theta=math.radians(3.0),
        omega=0.0,
        fuel=0.8,
    )
    env.reset(initial_state=safe, wind=WindConfig())
    _, land_reward, terminated, truncated, info = env.step(
        np.array([-1.0, 0.0], dtype=np.float32)
    )
    assert terminated is True
    assert truncated is False
    assert info["status"] == "landed"
    assert land_reward >= 100.0

    # Forced crash triggers terminated=True and reward <= -90.0
    crash = RocketState(
        x=0.0,
        y=0.01,
        vx=0.0,
        vy=-8.0,
        theta=0.0,
        omega=0.0,
        fuel=0.8,
    )
    env.reset(initial_state=crash, wind=WindConfig())
    _, crash_reward, terminated, truncated, info = env.step(
        np.array([-1.0, 0.0], dtype=np.float32)
    )
    assert terminated is True
    assert truncated is False
    assert info["status"] == "crashed"
    assert crash_reward <= -90.0


def test_timeout_sets_truncated() -> None:
    env = RocketLanderEnv()
    near_timeout = RocketState(
        x=0.0,
        y=40.0,
        vx=0.0,
        vy=0.0,
        theta=0.0,
        omega=0.0,
        fuel=1.0,
        steps=DEFAULT_CONFIG.max_steps - 1,
        t=(DEFAULT_CONFIG.max_steps - 1) * DEFAULT_CONFIG.dt,
    )
    env.reset(initial_state=near_timeout, wind=WindConfig())
    _, _, terminated, truncated, info = env.step(np.array([-1.0, 0.0], dtype=np.float32))

    assert terminated is False
    assert truncated is True
    assert info["status"] == "timeout"


def test_wind_sampler_domain_randomizes_reset() -> None:
    def sampler(rng: np.random.Generator) -> WindConfig:
        return WindConfig(
            base_accel=float(rng.uniform(-1.8, 1.8)),
            gust_amp=float(rng.uniform(0.0, 0.6)),
        )

    env = RocketLanderEnv(wind_sampler=sampler)
    env.reset(seed=123)
    wind_a = env.wind
    env.reset()
    wind_b = env.wind

    assert -1.8 <= wind_a.base_accel <= 1.8
    assert 0.0 <= wind_a.gust_amp <= 0.6
    assert wind_a != wind_b

    # Explicit wind overrides wind_sampler
    explicit = WindConfig(base_accel=0.5)
    env.reset(wind=explicit)
    assert env.wind == explicit
