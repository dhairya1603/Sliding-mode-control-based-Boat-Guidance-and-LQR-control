"""
obstacles.py
============
Obstacle handling inside guidance (Proposal Section 4.2).

(a) Vortex bias: rotate the line of sight near an obstacle so the boat
    curves around it instead of stalling in front of it,
        lambda_d = lambda + sum_i s_i * dlam_max * sigma(d_i)
    sigma goes smoothly from 1 (at D_keep) to 0 (at D_start).

(b) Higher-order control barrier function on h_i = |dp|^2 - D_i^2:
        h_ddot + (g1 + g2) h_dot + g1 g2 h >= 0
    which is linear in the guidance accelerations (a_t, a_n). A 3-variable
    QP keeps the commands as close as possible to the sliding-law commands
    while satisfying the barrier, thrust and turning limits.
"""

import math
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import minimize

from params import cross2


@dataclass
class Obstacle:
    c0: tuple                       # position at t = t_go [m]
    radius: float = 0.3             # physical radius [m]
    vel: tuple = (0.0, 0.0)         # constant velocity [m/s]
    t_go: float = 0.0               # time it starts moving [s]
    side: int = 0                   # +1 pass to starboard, -1 port, 0 automatic
    margin: float = 0.0             # extra keep-out (e.g. COLREG safe distance) [m]
    name: str = ""
    kind: str = "buoy"

    def center(self, t):
        dt = max(0.0, t - self.t_go)
        return np.array([self.c0[0] + self.vel[0] * dt, self.c0[1] + self.vel[1] * dt])

    def velocity(self, t):
        return np.array(self.vel) if t >= self.t_go else np.zeros(2)


def _sigma(d, d_keep, d_start):
    """Smooth step: 1 at d <= d_keep, 0 at d >= d_start. Returns (sigma, dsigma/dd)."""
    if d <= d_keep:
        return 1.0, 0.0
    if d >= d_start:
        return 0.0, 0.0
    w = d_start - d_keep
    tau = (d - d_keep) / w
    return 1.0 - 3 * tau ** 2 + 2 * tau ** 3, (-6 * tau + 6 * tau ** 2) / w


class ObstacleField:
    def __init__(self, obstacles, l_b, gp):
        self.obs = list(obstacles)
        self.l_b = l_b
        self.gp = gp
        self._side = {}              # sticky side choice per obstacle

    def d_start(self, V, rmax, obstacle=None, t=0.0):
        """Influence distance: keep-out + one turning radius
        (+ T_look seconds of the obstacle's own motion for a moving one)."""
        d = self.gp.D_keep + V / max(rmax, 1e-3)
        if obstacle is not None:
            d += self.gp.T_look * float(np.hypot(*obstacle.velocity(t)))
        return d

    def clearance(self, p, t, psi=None, length=2.1, beam=0.8):
        """True clearance between the hull (a length x beam rectangle at heading
        psi) and each obstacle disc. Guidance itself uses the conservative
        circumscribed radius l_b; this is the metric for 'did it touch'."""
        if not self.obs:
            return math.inf
        if psi is None:
            return min(np.linalg.norm(p - o.center(t)) - o.radius - self.l_b for o in self.obs)
        c, s = math.cos(psi), math.sin(psi)
        best = math.inf
        for o in self.obs:
            d = o.center(t) - p
            xb, yb = c * d[0] + s * d[1], -s * d[0] + c * d[1]     # obstacle in body axes
            dx = max(abs(xb) - 0.5 * length, 0.0)
            dy = max(abs(yb) - 0.5 * beam, 0.0)
            best = min(best, math.hypot(dx, dy) - o.radius)
        return best

    # ------------------------------------------------------------- vortex
    def vortex_bias(self, p, vg, R_vec, t, V, rmax):
        gp = self.gp
        bias, rate = 0.0, 0.0
        sig_max = 0.0
        for i, o in enumerate(self.obs):
            D_start = self.d_start(V, rmax, o, t)
            c = o.center(t)
            dp = p - c
            dist = float(np.hypot(*dp))
            d = dist - o.radius - self.l_b - o.margin
            if d >= D_start:
                self._side.pop(i, None)
                continue
            if o.side != 0:
                s = o.side
            else:
                if i not in self._side:
                    cr = cross2(R_vec, c - p)
                    self._side[i] = -1 if cr > 0 else 1
                s = self._side[i]
            sig, dsig = _sigma(d, gp.D_keep, D_start)
            ddot = float(dp @ (vg - o.velocity(t))) / max(dist, 1e-6)
            bias += s * gp.dlam_max * sig
            rate += s * gp.dlam_max * dsig * ddot
            sig_max = max(sig_max, sig)
        return bias, rate, sig_max

    # ------------------------------------------------------------- HOCBF
    def cbf_filter(self, a_t_star, a_n_star, p, vg, d_hat, t, V, rmax,
                   thr_lo, thr_hi, env_lo, env_hi, a_n_max):
        """Return (a_t, a_n, active, infeasible)."""
        gp = self.gp
        tv = vg / max(np.linalg.norm(vg), 1e-6)
        nv = np.array([-tv[1], tv[0]])
        rows = []
        for o in self.obs:
            c = o.center(t)
            dp = p - c
            d = float(np.hypot(*dp)) - o.radius - self.l_b
            # the CBF is the last-resort safety net: it acts only inside one
            # turning radius, so the COLREG-aware vortex bias leads the manoeuvre
            if d >= self.d_start(V, rmax):
                continue
            dv = vg - o.velocity(t)
            D = o.radius + self.l_b + gp.D_cbf + 0.5 * o.margin
            h = float(dp @ dp) - D * D
            hd = 2.0 * float(dp @ dv)
            rhs = (-2.0 * float(dv @ dv) - 2.0 * float(dp @ d_hat)
                   - (gp.gamma1 + gp.gamma2) * hd - gp.gamma1 * gp.gamma2 * h)
            rows.append((2.0 * float(dp @ tv), 2.0 * float(dp @ nv), rhs))
        if not rows:
            return a_t_star, a_n_star, False, False

        # quick exit: sliding-law command already safe and inside the envelope
        if all(g_t * a_t_star + g_n * a_n_star >= r for g_t, g_n, r in rows):
            return a_t_star, a_n_star, True, False

        def J(z):
            return ((z[0] - a_t_star) ** 2 + gp.w_n * (z[1] - a_n_star) ** 2
                    + gp.w_s * z[2] ** 2)

        def dJ(z):
            return np.array([2 * (z[0] - a_t_star), 2 * gp.w_n * (z[1] - a_n_star),
                             2 * gp.w_s * z[2]])

        cons = [{"type": "ineq", "fun": lambda z: z[0] - (env_lo - z[2])},
                {"type": "ineq", "fun": lambda z: (env_hi + z[2]) - z[0]}]
        for g_t, g_n, r in rows:
            cons.append({"type": "ineq",
                         "fun": (lambda z, g_t=g_t, g_n=g_n, r=r: g_t * z[0] + g_n * z[1] - r)})
        z0 = np.array([min(max(a_t_star, thr_lo), thr_hi), a_n_star, 0.0])
        res = minimize(J, z0, jac=dJ, method="SLSQP", constraints=cons,
                       bounds=[(thr_lo, thr_hi), (-a_n_max, a_n_max), (0.0, None)],
                       options={"maxiter": 50, "ftol": 1e-9})
        z = res.x
        ok = res.success and all(g_t * z[0] + g_n * z[1] >= r - 1e-6 for g_t, g_n, r in rows)
        if ok:
            return float(z[0]), float(z[1]), True, False
        # infeasible: brake and turn hardest away from the most violated barrier
        g_t, g_n, r = min(rows, key=lambda w: w[0] * a_t_star + w[1] * a_n_star - w[2])
        a_n = a_n_max if g_n > 0 else -a_n_max
        return thr_lo, a_n, True, True
