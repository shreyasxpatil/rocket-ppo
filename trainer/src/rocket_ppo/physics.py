"""Deterministic 2D rigid-body rocket landing physics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

FlightStatus = Literal["flying", "landed", "crashed", "timeout"]


@dataclass(frozen=True)
class RocketConfig:
    """Physical constants, limits, and safe-landing thresholds."""

    g: float = 9.81
    dt: float = 0.02
    max_steps: int = 1000
    mass: float = 1.0
    inertia: float = 1.2
    lever_arm: float = 1.5
    rot_damping: float = 0.35
    t_max: float = 22.0
    max_gimbal_rad: float = math.radians(25.0)
    fuel_burn_rate: float = 0.08
    pad_radius: float = 2.5
    safe_vy: float = 2.0
    safe_vx: float = 1.5
    safe_theta_rad: float = math.radians(10.0)
    bounds_x: float = 35.0
    bounds_y: float = 100.0
    bounds_theta_rad: float = math.radians(75.0)


DEFAULT_CONFIG = RocketConfig()


@dataclass(frozen=True)
class WindConfig:
    """Crosswind and sinusoidal gust parameters."""

    base_accel: float = 0.0
    gust_amp: float = 0.0
    gust_freq_hz: float = 0.25
    gust_phase: float = 0.0


@dataclass(frozen=True)
class RocketState:
    """Full rigid-body and telemetry state for a single simulation step."""

    x: float = 0.0
    y: float = 50.0
    vx: float = 0.0
    vy: float = 0.0
    theta: float = 0.0
    omega: float = 0.0
    fuel: float = 1.0
    steps: int = 0
    t: float = 0.0
    thrust_ratio: float = 0.0
    gimbal_rad: float = 0.0
    a_thrust_x: float = 0.0
    a_wind: float = 0.0
    status: FlightStatus = "flying"


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _classify_status(
    x: float,
    y: float,
    vx: float,
    vy: float,
    theta: float,
    steps: int,
    cfg: RocketConfig,
) -> FlightStatus:
    if y <= 0.0:
        is_safe = (
            abs(x) <= cfg.pad_radius
            and abs(vy) <= cfg.safe_vy
            and abs(vx) <= cfg.safe_vx
            and abs(theta) <= cfg.safe_theta_rad
        )
        return "landed" if is_safe else "crashed"

    if abs(x) > cfg.bounds_x or y > cfg.bounds_y or abs(theta) > cfg.bounds_theta_rad:
        return "crashed"

    if steps >= cfg.max_steps:
        return "timeout"

    return "flying"


def compute_wind(t: float, wind: WindConfig) -> float:
    """Compute lateral wind acceleration (m/s^2) at simulation time t."""
    return wind.base_accel + wind.gust_amp * math.sin(
        2.0 * math.pi * wind.gust_freq_hz * t + wind.gust_phase
    )


def step_physics(
    state: RocketState,
    thrust_cmd: float,
    gimbal_cmd: float,
    wind: WindConfig,
    cfg: RocketConfig = DEFAULT_CONFIG,
) -> RocketState:
    """Advance rocket rigid-body dynamics by one dt step using semi-implicit Euler."""
    if state.status != "flying":
        return state

    clamped_thrust = _clip(float(thrust_cmd), -1.0, 1.0)
    clamped_gimbal = _clip(float(gimbal_cmd), -1.0, 1.0)

    thrust_ratio = 0.0 if state.fuel <= 0.0 else (clamped_thrust + 1.0) * 0.5
    gimbal_rad = clamped_gimbal * cfg.max_gimbal_rad

    thrust_force = thrust_ratio * cfg.t_max
    thrust_accel = thrust_force / cfg.mass
    phi = state.theta + gimbal_rad

    a_thrust_x = thrust_accel * math.sin(phi)
    a_thrust_y = thrust_accel * math.cos(phi)
    a_wind = compute_wind(state.t, wind)

    ax = a_thrust_x + a_wind
    ay = a_thrust_y - cfg.g
    alpha = (
        -thrust_force * math.sin(gimbal_rad) * cfg.lever_arm - cfg.rot_damping * state.omega
    ) / cfg.inertia

    vx = state.vx + ax * cfg.dt
    vy = state.vy + ay * cfg.dt
    omega = state.omega + alpha * cfg.dt

    x = state.x + vx * cfg.dt
    y = state.y + vy * cfg.dt
    theta = state.theta + omega * cfg.dt

    fuel = max(0.0, state.fuel - cfg.fuel_burn_rate * thrust_ratio * cfg.dt)
    steps = state.steps + 1
    t = state.t + cfg.dt

    status = _classify_status(x, y, vx, vy, theta, steps, cfg)
    if y <= 0.0:
        y = 0.0

    return RocketState(
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        theta=theta,
        omega=omega,
        fuel=fuel,
        steps=steps,
        t=t,
        thrust_ratio=thrust_ratio,
        gimbal_rad=gimbal_rad,
        a_thrust_x=a_thrust_x,
        a_wind=a_wind,
        status=status,
    )


def generate_eval_starts(seed: int = 42, count: int = 100) -> list[RocketState]:
    """Generate deterministic initial rocket states using NumPy PCG64."""
    rng = np.random.Generator(np.random.PCG64(seed))
    max_theta = math.radians(15.0)
    starts: list[RocketState] = []

    for _ in range(count):
        starts.append(
            RocketState(
                x=float(rng.uniform(-15.0, 15.0)),
                y=float(rng.uniform(45.0, 70.0)),
                vx=float(rng.uniform(-2.5, 2.5)),
                vy=float(rng.uniform(-8.0, -2.0)),
                theta=float(rng.uniform(-max_theta, max_theta)),
                omega=float(rng.uniform(-0.3, 0.3)),
                fuel=1.0,
            )
        )

    return starts
