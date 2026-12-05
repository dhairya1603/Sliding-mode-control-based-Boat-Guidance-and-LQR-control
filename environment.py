"""
environment.py
==============
Water environment: current, wind, depth profile and depth-dependent waves.

Proposal Section 2 (Disturbances):
    omega_0^2 = g k tanh(k h)                      (dispersion relation)
    omega_e   = | omega_0 - k(h) U cos(mu) |       (encounter frequency)
    d_wave(t) = A(h) * sin(theta(t) + phase),  theta_dot = omega_e

A wave train keeps its absolute frequency omega_0 when it moves into
shallower water; the wavenumber k(h) changes, and therefore so does the
frequency the moving boat feels.
"""

import math
from dataclasses import dataclass, field
import numpy as np

G = 9.81


# =============================================================================
# Wave physics
# =============================================================================

def wavenumber(omega0, h, iters=8):
    """Solve omega0^2 = g k tanh(k h) for k by Newton iteration."""
    h = max(h, 0.05)
    w2 = omega0 * omega0
    # good start: blend of deep and shallow water limits
    k = max(w2 / G, omega0 / math.sqrt(G * h))
    for _ in range(iters):
        th = math.tanh(k * h)
        f = G * k * th - w2
        df = G * th + G * k * h * (1.0 - th * th)
        k_new = k - f / df
        if k_new <= 0:
            k_new = 0.5 * k
        if abs(k_new - k) < 1e-12:
            k = k_new
            break
        k = k_new
    return k


def encounter_frequency(omega0, k, U, mu):
    """omega_e = |omega0 - k U cos(mu)|, mu = wave direction - heading."""
    return abs(omega0 - k * U * math.cos(mu))


# =============================================================================
# Depth profile
# =============================================================================

@dataclass
class DepthProfile:
    """Depth varies linearly along North (x) between x0 and x1."""
    h0: float = 20.0
    h1: float = 20.0
    x0: float = 0.0
    x1: float = 100.0

    def __call__(self, x, y):
        if self.x1 == self.x0:
            return self.h0
        s = min(max((x - self.x0) / (self.x1 - self.x0), 0.0), 1.0)
        return self.h0 + s * (self.h1 - self.h0)


# =============================================================================
# Wave specification
# =============================================================================

@dataclass
class WaveSpec:
    omega0: float = 1.8                      # absolute wave frequency [rad/s]
    beta_w: float = 0.0                      # propagation direction [rad]
    A: tuple = (4.0, 10.0, 6.0)              # force/moment amplitudes at h_ref
    phases: tuple = (0.0, 0.6, 1.2)          # [rad]
    h_ref: float = 20.0                      # depth at which A is given
    shoal_max: float = 1.8                   # cap on the shoaling factor

    def shoaling(self, h):
        """Green's-law style growth of amplitude in shallow water."""
        return min((self.h_ref / max(h, 0.1)) ** 0.25, self.shoal_max)


# =============================================================================
# Environment
# =============================================================================

class Environment:
    """
    Truth environment used by the simulator.

    current      : earth-frame water current [m/s] (enters the kinematics)
    wind_force   : earth-frame mean wind force on the hull [N]
    wind_moment  : mean yaw moment [N m]
    waves        : WaveSpec or None
    depth        : DepthProfile
    """

    def __init__(self, current=(0.0, 0.0), wind_force=(0.0, 0.0),
                 wind_moment=0.0, waves=None, depth=None):
        self.current = np.asarray(current, dtype=float)
        self.wind_force = np.asarray(wind_force, dtype=float)
        self.wind_moment = float(wind_moment)
        self.waves = waves
        self.depth = depth if depth is not None else DepthProfile()
        self.theta = 0.0          # integrated wave phase
        self.omega_e = 0.0        # last true encounter frequency

    # ------------------------------------------------------------------ waves
    def true_omega_e(self, x, y, psi, u):
        if self.waves is None:
            return 0.0
        h = self.depth(x, y)
        k = wavenumber(self.waves.omega0, h)
        return encounter_frequency(self.waves.omega0, k, u, self.waves.beta_w - psi)

    def advance(self, dt, x, y, psi, u):
        """Integrate the wave phase with the current encounter frequency."""
        self.omega_e = self.true_omega_e(x, y, psi, u)
        self.theta += self.omega_e * dt

    # ----------------------------------------------------------------- forces
    def forces(self, x, y, psi):
        """Body-frame disturbance (X_d, Y_d, N_d) acting on the hull."""
        c, s = math.cos(psi), math.sin(psi)
        Fx, Fy = self.wind_force
        Xd = c * Fx + s * Fy
        Yd = -s * Fx + c * Fy
        Nd = self.wind_moment
        if self.waves is not None:
            w = self.waves
            sh = w.shoaling(self.depth(x, y))
            Xd += sh * w.A[0] * math.sin(self.theta + w.phases[0])
            Yd += sh * w.A[1] * math.sin(self.theta + w.phases[1])
            Nd += sh * w.A[2] * math.sin(self.theta + w.phases[2])
        return Xd, Yd, Nd
