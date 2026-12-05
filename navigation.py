"""
navigation.py
=============
Sensors and state estimator (the "Navigation" block of the GNC diagram).

Sensors: RTK-GNSS (position, ground velocity), compass, gyro, speed log,
echo sounder. Estimator: extended Kalman filter at the control rate with
state  s = [x, y, psi, u, v, r, V_cx, V_cy].

The navigator also provides
  * omega_e_hat : encounter frequency for the controller's internal model,
                  from the measured depth (proposal Section 2 / 6.4)
  * d_hat       : slow disturbance acceleration for the guidance law,
                  low-pass of (measured ground accel - model-predicted accel)
"""

import math
from dataclasses import dataclass
import numpy as np

from params import wrap
from boat_dynamics import rigid_body_rhs
from environment import wavenumber, encounter_frequency, G


@dataclass
class Estimate:
    t: float
    x: float
    y: float
    psi: float
    u: float
    v: float
    r: float
    Vc: np.ndarray
    depth: float
    omega_e: float
    d_hat: np.ndarray          # earth-frame slow disturbance acceleration

    @property
    def p(self):
        return np.array([self.x, self.y])

    @property
    def vg(self):
        c, s = math.cos(self.psi), math.sin(self.psi)
        return np.array([self.u * c - self.v * s + self.Vc[0],
                         self.u * s + self.v * c + self.Vc[1]])

    @property
    def V(self):
        return float(np.hypot(*self.vg))

    @property
    def chi(self):
        vg = self.vg
        return math.atan2(vg[1], vg[0])


class Sensors:
    """Noisy measurements of the truth at their own rates."""

    def __init__(self, nav_params, rng, dt_ctrl):
        self.np = nav_params
        self.rng = rng
        self.dt = dt_ctrl
        self.k = 0
        self.n_gnss = max(1, int(round(1.0 / (nav_params.rate_gnss * dt_ctrl))))
        self.n_log = max(1, int(round(1.0 / (nav_params.rate_log * dt_ctrl))))
        self.n_depth = max(1, int(round(1.0 / (nav_params.rate_depth * dt_ctrl))))

    def measure(self, plant, env):
        q = self.np
        n = self.rng.normal
        x, y, psi, u, v, r = plant.s[:6]
        meas = {"psi": wrap(psi + n(0, q.sig_psi)), "r": r + n(0, q.sig_r)}
        if self.k % self.n_gnss == 0:
            vg = plant.ground_velocity(env.current)
            meas["pos"] = np.array([x + n(0, q.sig_pos), y + n(0, q.sig_pos)])
            meas["vel"] = vg + n(0, q.sig_vel, 2)
        if self.k % self.n_log == 0:
            meas["u"] = u + n(0, q.sig_u)
        if self.k % self.n_depth == 0:
            meas["depth"] = env.depth(x, y) + n(0, q.sig_h)
        self.k += 1
        return meas


class EKF:
    """Extended Kalman filter on s = [x, y, psi, u, v, r, Vcx, Vcy]."""

    def __init__(self, design, nav_params, s0, dt):
        self.p = design
        self.q = nav_params
        self.dt = dt
        self.s = np.array(s0, dtype=float)
        self.P = np.diag([1.0, 1.0, 0.05, 0.1, 0.1, 0.05, 0.1, 0.1])
        q = nav_params
        self.Qc = np.diag([q.q_pos, q.q_pos, q.q_psi, q.q_u, q.q_v, q.q_r, q.q_c, q.q_c])

    def _f(self, s, T, delta):
        x, y, psi, u, v, r, cx, cy = s
        d = rigid_body_rhs(x, y, psi, u, v, r, T, delta, 0.0, 0.0, 0.0, cx, cy, self.p)
        return np.array(d + (0.0, 0.0))

    def predict(self, T, delta):
        dt = self.dt
        s = self.s
        f0 = self._f(s, T, delta)
        F = np.eye(8)
        eps = 1e-5
        for i in range(8):
            sp = s.copy()
            sp[i] += eps
            F[:, i] += dt * (self._f(sp, T, delta) - f0) / eps
        self.s = s + dt * f0
        self.s[2] = wrap(self.s[2])
        self.P = F @ self.P @ F.T + self.Qc * dt

    def _update(self, z, hx, H, Rm, angle_rows=()):
        y = z - hx
        for i in angle_rows:
            y[i] = wrap(y[i])
        S = H @ self.P @ H.T + Rm
        K = np.linalg.solve(S, H @ self.P).T
        self.s = self.s + K @ y
        self.s[2] = wrap(self.s[2])
        I = np.eye(8)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ Rm @ K.T

    def update(self, meas):
        q = self.q
        s = self.s
        # compass + gyro (every step)
        H = np.zeros((2, 8)); H[0, 2] = 1.0; H[1, 5] = 1.0
        self._update(np.array([meas["psi"], meas["r"]]), s[[2, 5]], H,
                     np.diag([q.sig_psi ** 2, q.sig_r ** 2]), angle_rows=(0,))
        if "pos" in meas:
            H = np.zeros((2, 8)); H[0, 0] = 1.0; H[1, 1] = 1.0
            self._update(meas["pos"], self.s[[0, 1]], H, np.eye(2) * q.sig_pos ** 2)
        if "vel" in meas:
            x, y, psi, u, v, r, cx, cy = self.s
            c, sn = math.cos(psi), math.sin(psi)
            hx = np.array([u * c - v * sn + cx, u * sn + v * c + cy])
            H = np.zeros((2, 8))
            H[0, 2] = -u * sn - v * c; H[0, 3] = c; H[0, 4] = -sn; H[0, 6] = 1.0
            H[1, 2] = u * c - v * sn;  H[1, 3] = sn; H[1, 4] = c;  H[1, 7] = 1.0
            self._update(meas["vel"], hx, H, np.eye(2) * q.sig_vel ** 2)
        if "u" in meas:
            H = np.zeros((1, 8)); H[0, 3] = 1.0
            self._update(np.array([meas["u"]]), self.s[[3]], H, np.array([[q.sig_u ** 2]]))


class Navigator:
    """Sensors + EKF + depth/omega_e estimation + slow-disturbance estimate."""

    def __init__(self, design, nav_params, waves, rng, plant, env, dt_ctrl):
        self.p = design
        self.q = nav_params
        self.waves = waves
        self.dt = dt_ctrl
        self.sensors = Sensors(nav_params, rng, dt_ctrl)
        x, y, psi, u, v, r = plant.s[:6]
        s0 = [x + rng.normal(0, 0.3), y + rng.normal(0, 0.3), psi + rng.normal(0, 0.03),
              u, 0.0, 0.0, 0.0, 0.0]
        self.ekf = EKF(design, nav_params, s0, dt_ctrl)
        self.depth = env.depth(x, y)
        self.omega_e = waves.omega0 if waves is not None else 0.0
        self.d_hat = np.zeros(2)
        self._vg_prev = None
        self._a_lp = np.zeros(2)

    def omega_from(self, depth, u, psi):
        w = self.waves
        if w is None:
            return 0.0
        mode = self.q.omega_mode
        if mode == "fixed":
            return w.omega0
        k = w.omega0 ** 2 / G if mode == "deep" else wavenumber(w.omega0, depth)
        return encounter_frequency(w.omega0, k, max(u, 0.0), w.beta_w - psi)

    def update(self, t, plant, env, T_applied, delta_applied, a_cmd_earth):
        meas = self.sensors.measure(plant, env)
        self.ekf.predict(T_applied, delta_applied)
        self.ekf.update(meas)
        x, y, psi, u, v, r, cx, cy = self.ekf.s
        dt = self.dt

        if "depth" in meas:
            self.depth += (meas["depth"] - self.depth) * min(1.0, dt * self.q.rate_depth)
        w_raw = self.omega_from(self.depth, u, psi)
        self.omega_e += (w_raw - self.omega_e) * dt / self.q.tau_omega

        # slow disturbance: LPF(measured ground accel - accel the design model
        # predicts for the applied thrust and angle with no disturbance)
        c, sn = math.cos(psi), math.sin(psi)
        vg = np.array([u * c - v * sn + cx, u * sn + v * c + cy])
        f = rigid_body_rhs(x, y, psi, u, v, r, T_applied, delta_applied,
                           0.0, 0.0, 0.0, cx, cy, self.p)
        ab = (f[3] - v * r, f[4] + u * r)          # body-axis accel of the ground velocity
        a_model = np.array([c * ab[0] - sn * ab[1], sn * ab[0] + c * ab[1]])
        if self._vg_prev is not None:
            a_meas = (vg - self._vg_prev) / dt
            self._a_lp += (a_meas - a_model - self._a_lp) * dt / 0.5   # de-noise
            resid = self._a_lp
            self.d_hat += (resid - self.d_hat) * dt / self.q.tau_dhat
            nrm = np.linalg.norm(self.d_hat)
            if nrm > self.q.dhat_max:
                self.d_hat *= self.q.dhat_max / nrm
        self._vg_prev = vg

        return Estimate(t, x, y, psi, u, v, r, np.array([cx, cy]),
                        self.depth, self.omega_e, self.d_hat.copy())
