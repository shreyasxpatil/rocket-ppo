"""Reinforcement learning environment with 9-dim IMU observation and shaped rewards."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from rocket_ppo.physics import (
    DEFAULT_CONFIG,
    RocketConfig,
    RocketState,
    WindConfig,
    step_physics,
)

OBS_DIM = 9
ACT_DIM = 2

WindSampler = Callable[[np.random.Generator], WindConfig] | Callable[[], WindConfig]


def compute_observation(
    state: RocketState,
    prev_vx: float | None,
    prev_a_thrust_x: float,
    cfg: RocketConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Build the 9-element float32 observation vector with IMU lateral disturbance."""
    imu_lat_disturbance = (
        0.0
        if prev_vx is None
        else ((state.vx - prev_vx) / cfg.dt - prev_a_thrust_x) / cfg.g
    )
    return np.array(
        [
            state.x / 15.0,
            state.y / 70.0,
            state.vx / 15.0,
            state.vy / 20.0,
            math.sin(state.theta),
            math.cos(state.theta),
            state.omega / 3.0,
            state.fuel,
            imu_lat_disturbance,
        ],
        dtype=np.float32,
    )


def _potential(state: RocketState) -> float:
    """Potential function guiding position, velocity, and upright attitude to the pad."""
    return -(
        2.5 * math.hypot(state.x / 15.0, state.y / 70.0)
        + 1.5 * math.hypot(state.vx / 10.0, state.vy / 15.0)
        + 1.2 * abs(state.theta)
    )


class RocketLanderEnv:
    """2D rocket landing environment compatible with Gymnasium-style reset/step."""

    def __init__(
        self,
        cfg: RocketConfig = DEFAULT_CONFIG,
        wind: WindConfig | None = None,
        wind_sampler: WindSampler | None = None,
        gamma: float = 0.99,
    ) -> None:
        self.cfg = cfg
        self._default_wind = wind if wind is not None else WindConfig()
        self._wind_sampler = wind_sampler
        self._wind_sampler_takes_rng = (
            len(inspect.signature(wind_sampler).parameters) > 0
            if wind_sampler is not None
            else False
        )
        self.gamma = gamma

        self._rng = np.random.Generator(np.random.PCG64())
        self.wind: WindConfig = self._default_wind
        self.state: RocketState = RocketState()
        self._prev_gimbal_cmd: float | None = None
        self._last_obs: np.ndarray = np.zeros(OBS_DIM, dtype=np.float32)

    def _sample_initial_state(self) -> RocketState:
        max_theta = math.radians(15.0)
        return RocketState(
            x=float(self._rng.uniform(-15.0, 15.0)),
            y=float(self._rng.uniform(45.0, 70.0)),
            vx=float(self._rng.uniform(-2.5, 2.5)),
            vy=float(self._rng.uniform(-8.0, -2.0)),
            theta=float(self._rng.uniform(-max_theta, max_theta)),
            omega=float(self._rng.uniform(-0.3, 0.3)),
            fuel=1.0,
        )

    def _sample_wind(self) -> WindConfig:
        if self._wind_sampler is None:
            return self._default_wind
        if self._wind_sampler_takes_rng:
            return self._wind_sampler(self._rng)  # type: ignore[call-arg]
        return self._wind_sampler()  # type: ignore[call-arg]

    @staticmethod
    def _build_info(state: RocketState) -> dict[str, Any]:
        return {
            "status": state.status,
            "state": state,
            "center_offset": abs(state.x),
            "landing_speed": math.hypot(state.vx, state.vy),
        }

    def _compute_reward(
        self,
        prev_state: RocketState,
        next_state: RocketState,
        clamped_gimbal: float,
    ) -> float:
        shaping = self.gamma * _potential(next_state) - _potential(prev_state)
        fuel_penalty = -0.005 * next_state.thrust_ratio
        gimbal_delta = (
            0.0 if self._prev_gimbal_cmd is None else abs(clamped_gimbal - self._prev_gimbal_cmd)
        )
        gimbal_penalty = -0.002 * abs(clamped_gimbal) - 0.003 * gimbal_delta
        omega_penalty = -0.002 * abs(next_state.omega)

        reward = shaping + fuel_penalty + gimbal_penalty + omega_penalty
        if next_state.status == "landed":
            reward += 100.0 + 20.0 * next_state.fuel
        elif next_state.status == "crashed":
            reward -= 100.0
        return float(reward)

    def reset(
        self,
        seed: int | None = None,
        initial_state: RocketState | None = None,
        wind: WindConfig | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset episode state and wind, returning the initial observation and info."""
        if seed is not None:
            self._rng = np.random.Generator(np.random.PCG64(seed))

        self.state = initial_state if initial_state is not None else self._sample_initial_state()
        self.wind = wind if wind is not None else self._sample_wind()
        self._prev_gimbal_cmd = None

        obs = compute_observation(
            self.state,
            prev_vx=None,
            prev_a_thrust_x=0.0,
            cfg=self.cfg,
        )
        self._last_obs = obs
        return obs, self._build_info(self.state)

    def step(
        self,
        action: np.ndarray | Sequence[float],
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance simulation one step and return (obs, reward, terminated, truncated, info)."""
        if self.state.status != "flying":
            return (
                self._last_obs.copy(),
                0.0,
                self.state.status in ("landed", "crashed"),
                self.state.status == "timeout",
                self._build_info(self.state),
            )

        prev_state = self.state
        thrust_cmd = float(action[0])
        gimbal_cmd = float(action[1])
        clamped_gimbal = max(-1.0, min(1.0, gimbal_cmd))

        next_state = step_physics(prev_state, thrust_cmd, gimbal_cmd, self.wind, self.cfg)
        # next_state.a_thrust_x is the lateral thrust accel applied over [t - dt, t].
        obs = compute_observation(
            next_state,
            prev_vx=prev_state.vx,
            prev_a_thrust_x=next_state.a_thrust_x,
            cfg=self.cfg,
        )
        reward = self._compute_reward(prev_state, next_state, clamped_gimbal)

        self.state = next_state
        self._prev_gimbal_cmd = clamped_gimbal
        self._last_obs = obs

        terminated = next_state.status in ("landed", "crashed")
        truncated = next_state.status == "timeout"
        return obs, reward, terminated, truncated, self._build_info(next_state)
