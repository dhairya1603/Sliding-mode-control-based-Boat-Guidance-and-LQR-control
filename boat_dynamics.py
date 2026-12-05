"""
boat_dynamics.py
================
Nonlinear 3-DOF model of the single-hull boat with one vectored thruster
(Proposal Section 2).

Kinematics (water current V_c enters here):
    x_dot   = u cos(psi) - v sin(psi) + V_cx
    y_dot   = u sin(psi) + v cos(psi) + V_cy
    psi_dot = r

Dynamics (m_u = m + X_udot, m_v = m + Y_vdot, m_r = I_z + N_rdot):
    m_u u_dot = m_v v r - X_u u + T cos(delta) + X_d
    m_v v_dot = -m_u u r - Y_v v - Y_r r + T sin(delta) + Y_d
    m_r r_dot = (m_u - m_v) u v - N_v v - N_r r - L T sin(delta) + N_d

Actuators: first-order thrust lag and a rate-limited servo.
"""

import math
import numpy as np


def rigid_body_rhs(x, y, psi, u, v, r, T, delta, Xd, Yd, Nd, Vcx, Vcy, p, munk=True):
    """Right-hand side of the 6 rigid-body states. Pure floats for speed."""
    c, s = math.cos(psi), math.sin(psi)
    mu, mv, mr = p.m + p.X_udot, p.m + p.Y_vdot, p.Iz + p.N_rdot
    Tc, Ts = T * math.cos(delta), T * math.sin(delta)
    xd = u * c - v * s + Vcx
    yd = u * s + v * c + Vcy
    psid = r
    ud = (mv * v * r - p.X_u * u + Tc + Xd) / mu
    vd = (-mu * u * r - p.Y_v * v - p.Y_r * r + Ts + Yd) / mv
    munk_term = (mu - mv) * u * v if munk else 0.0
    rd = (munk_term - p.N_v * v - p.N_r * r - p.L * Ts + Nd) / mr
    return xd, yd, psid, ud, vd, rd


class BoatPlant:
    """
    True boat. State s = [x, y, psi, u, v, r, T, delta] where T and delta are
    the *actual* actuator outputs (after lag and rate limit).
    """

    def __init__(self, params, x=0.0, y=0.0, psi=0.0, u=0.0, v=0.0, r=0.0):
        self.p = params
        T0 = params.X_u * u
        self.s = [x, y, psi, u, v, r, T0, 0.0]

    # ----------------------------------------------------------------------
    def _deriv(self, s, T_cmd, d_cmd, dist, Vc):
        p = self.p
        x, y, psi, u, v, r, T, delta = s
        f = rigid_body_rhs(x, y, psi, u, v, r, T, delta,
                           dist[0], dist[1], dist[2], Vc[0], Vc[1], p)
        Td = (T_cmd - T) / p.tau_T
        dd = (d_cmd - delta) / p.tau_delta
        dd = max(-p.delta_rate_max, min(p.delta_rate_max, dd))
        return f + (Td, dd)

    def step(self, dt, T_cmd, delta_cmd, dist, Vc):
        """One RK4 step with commands held constant (zero-order hold)."""
        p = self.p
        T_cmd = min(max(T_cmd, p.T_min), p.T_max)
        delta_cmd = min(max(delta_cmd, -p.delta_max), p.delta_max)
        s = self.s
        k1 = self._deriv(s, T_cmd, delta_cmd, dist, Vc)
        s2 = [a + 0.5 * dt * b for a, b in zip(s, k1)]
        k2 = self._deriv(s2, T_cmd, delta_cmd, dist, Vc)
        s3 = [a + 0.5 * dt * b for a, b in zip(s, k2)]
        k3 = self._deriv(s3, T_cmd, delta_cmd, dist, Vc)
        s4 = [a + dt * b for a, b in zip(s, k3)]
        k4 = self._deriv(s4, T_cmd, delta_cmd, dist, Vc)
        self.s = [a + dt / 6.0 * (b + 2 * c + 2 * d + e)
                  for a, b, c, d, e in zip(s, k1, k2, k3, k4)]
        # keep actuators inside their physical range
        self.s[6] = min(max(self.s[6], p.T_min), p.T_max)
        self.s[7] = min(max(self.s[7], -p.delta_max), p.delta_max)

    # ------------------------------------------------------------ accessors
    @property
    def pos(self):
        return np.array(self.s[0:2])

    def ground_velocity(self, Vc):
        x, y, psi, u, v, r = self.s[:6]
        c, s = math.cos(psi), math.sin(psi)
        return np.array([u * c - v * s + Vc[0], u * s + v * c + Vc[1]])
