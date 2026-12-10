"""Common physics formulas."""

from __future__ import annotations

import math

from cds.core._numeric import finite_number
from cds.scientific.constants import get_constant


def _non_negative(value: float, name: str) -> float:
    result = finite_number(value, name)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def kinetic_energy(mass: float, velocity: float) -> float:
    """KE = 0.5 * m * v^2"""
    mass = _non_negative(mass, "mass")
    velocity = finite_number(velocity, "velocity")
    return (0.5 * mass) * velocity * velocity


def gravitational_force(m1: float, m2: float, r: float) -> float:
    """F = G * m1 * m2 / r^2"""
    G = get_constant("G")
    m1 = _non_negative(m1, "m1")
    m2 = _non_negative(m2, "m2")
    r = finite_number(r, "r")
    if r == 0:
        raise ValueError("distance can't be zero")
    if r < 0:
        raise ValueError("distance must be positive")
    return ((G * m1) / r) * m2 / r


def wave_frequency(wavelength: float) -> float:
    """f = c / lambda"""
    c = get_constant("c")
    wavelength = finite_number(wavelength, "wavelength")
    if wavelength <= 0:
        raise ValueError("wavelength must be positive")
    return c / wavelength


def ideal_gas_pressure(n_moles: float, temperature: float, volume: float) -> float:
    """PV = nRT => P = nRT/V"""
    R = get_constant("R")
    n_moles = finite_number(n_moles, "n_moles")
    temperature = finite_number(temperature, "temperature")
    volume = finite_number(volume, "volume")
    if volume <= 0:
        raise ValueError("volume must be positive")
    return ((n_moles / volume) * temperature) * R


def photon_energy(frequency: float) -> float:
    """E = h * f"""
    h = get_constant("h")
    frequency = _non_negative(frequency, "frequency")
    return h * frequency


def schwarzschild_radius(mass: float) -> float:
    """r_s = 2GM/c^2"""
    G = get_constant("G")
    c = get_constant("c")
    mass = _non_negative(mass, "mass")
    return 2 * G * mass / c**2


def de_broglie_wavelength(mass: float, velocity: float) -> float:
    """lambda = h / (m * v)"""
    h = get_constant("h")
    mass = finite_number(mass, "mass")
    velocity = finite_number(velocity, "velocity")
    if mass == 0 or velocity == 0:
        raise ValueError("momentum can't be zero")
    mv = mass * velocity
    if math.isinf(mv):
        raise OverflowError("momentum overflow: result is not finite")
    if mv == 0.0:
        # Product underflowed (e.g. 1e-162 * 1e-162) although neither
        # factor is zero: divide stepwise instead of reporting zero momentum.
        return (h / mass) / velocity
    return h / mv


def escape_velocity(mass: float, radius: float) -> float:
    """v_esc = sqrt(2GM/r)"""
    G = get_constant("G")
    mass = _non_negative(mass, "mass")
    radius = finite_number(radius, "radius")
    if radius <= 0:
        raise ValueError("radius must be positive")
    return math.sqrt(2 * G * mass / radius)


def coulomb_force(q1: float, q2: float, r: float) -> float:
    """Coulomb's law: ``F = k * |q1 q2| / r^2`` (SI, returns magnitude).

    Uses ``k = 1 / (4 π ε0)`` with ``ε0`` from :mod:`cds.scientific.constants`.
    """
    q1 = finite_number(q1, "q1")
    q2 = finite_number(q2, "q2")
    r = finite_number(r, "r")
    if r == 0:
        raise ValueError("distance can't be zero")
    if r < 0:
        raise ValueError("distance must be positive")
    eps0 = get_constant("epsilon_0")
    k = 1.0 / (4.0 * math.pi * eps0)
    return ((k * abs(q1)) / r) * (abs(q2) / r)


def centripetal_acceleration(velocity: float, radius: float) -> float:
    """``a = v^2 / r`` (magnitude)."""
    velocity = finite_number(velocity, "velocity")
    radius = finite_number(radius, "radius")
    if radius <= 0:
        raise ValueError("radius must be positive")
    return (velocity / radius) * velocity


def pendulum_period(length: float, g: float | None = None) -> float:
    """Small-angle simple pendulum period ``T = 2π √(L/g)``."""
    length = finite_number(length, "length")
    if length <= 0:
        raise ValueError("length must be positive")
    gravity = get_constant("g") if g is None else finite_number(g, "g")
    if gravity <= 0:
        raise ValueError("g must be positive")
    return 2.0 * math.pi * math.sqrt(length / gravity)


def doppler_frequency(
    f0: float,
    v_source: float = 0.0,
    v_observer: float = 0.0,
    v_sound: float | None = None,
) -> float:
    """1-D acoustic Doppler: ``f = f0 * (v + vo) / (v + vs)``.

    Sign convention: positive ``v_source`` means the source moves **away**
    from the observer (denominator increases → lower pitch). Positive
    ``v_observer`` means the observer moves **toward** the source.
    """
    f0 = finite_number(f0, "f0")
    v_source = finite_number(v_source, "v_source")
    v_observer = finite_number(v_observer, "v_observer")
    if f0 <= 0:
        raise ValueError("f0 must be positive")
    v = 343.0 if v_sound is None else finite_number(v_sound, "v_sound")
    if v <= 0:
        raise ValueError("v_sound must be positive")
    den = v + v_source
    if den <= 0:
        raise ValueError("denominator (v + v_source) must be positive")
    return f0 * (v + v_observer) / den
