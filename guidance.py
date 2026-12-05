"""
guidance.py
===========
Outer loop: planar range-dependent sliding-mode guidance (SMC-RO),
Proposal Section 3. A pure-pursuit LOS law is included as a baseline.

Heading error (signed):      e = wrap(chi - lambda_d)
Heading-error dynamics:      e_dot = (a_n + d_n)/V + (V/R) sin(chi - lambda) - bias_dot
Reaching law:                e_dot = -k_e e - eps(R) sat(e/phi)
Turning command (closed form, then limited to V r_max):
    a_n = -V [k_e e + eps(R) sat(e/phi) + (V/R) sin(chi - lambda) - bias_dot] - d_n
Range-dependent coefficient (rho = R/R0):
    eps(R) = min(eps0 Phi(rho), eps_cap)   for R > R_th,   0 otherwise
    eps_cap = r_max - k_e|e| - (V/R)|sin(chi - lambda)| - |d_n|/V
Speed command: minimise a_t^2 + a_n^2 + w_P P subject to the speed envelope
and thrust limits -> closed form  a_t = clip(-w_P m_u u/(2 eta0), a_lo, a_hi).
"""

import math
import numpy as np

from params import wrap


# =============================================================================
# The seven shaping functions Phi(rho), rho = R/R0 in [0, 1]
# =============================================================================

def make_phi(name, Gamma_max=3.0):
    e = math.e
    table = {
        "constant":        lambda r: 1.0,
        "linear":          lambda r: r,
        "quadratic":       lambda r: r ** 2,
        "cubic":           lambda r: r ** 3,
        "exponential":     lambda r: (math.exp(r) - 1.0) / (e - 1.0),
        "quadratic_cubic": lambda r: 0.5 * r ** 2 + 0.5 * r ** 3,
        "terminal_rigid":  lambda r: min(1.0 / max(r, 1e-9), Gamma_max),
    }
    return table[name]


PHI_NAMES = ["constant", "linear", "quadratic", "cubic",
             "exponential", "quadratic_cubic", "terminal_rigid"]


def sat(x):
    return max(-1.0, min(1.0, x))


# =============================================================================
# Speed envelope  (Section 3.5)
# =============================================================================

def envelope_b(design, R0, V0, Vf):
    """Largest b in [0, 9] that the hull drag can follow when decelerating
    (Section 7: b <= X_u R0 ln10 / (m_u (V0 - Vf)))."""
    if V0 <= Vf + 1e-6:
        return 9.0
    return float(min(9.0, design.X_u * R0 * math.log(10) / (design.m_u * (V0 - Vf))))


def speed_envelope(rho, V0, Vf, b, kappa, dV, V_steer):
    rho = min(max(rho, 0.0), 1.0)
    c = 9.0 - b
    L = math.log10(1.0 + b * rho + c * rho * rho)
    VM = Vf + (V0 - Vf) * L
    Vk = Vf + kappa * (V0 - Vf) * L
    Vu = max(VM, Vk) + dV
    Vl = max(V_steer, min(VM, Vk) - dV)
    return Vl, Vu, VM


# =============================================================================
# Common pieces
# =============================================================================

def thrust_interval(design, gp, u, v, r, T_floor=0.0):
    """Range of along-track acceleration the thruster can produce
    (T_floor keeps enough thrust to steer)."""
    mu, mv = design.m_u, design.m_v
    lo = (max(design.T_min, T_floor) - design.X_u * u + mv * v * r) / mu
    hi = (gp.thrust_margin * design.T_max - design.X_u * u + mv * v * r) / mu
    return lo, hi


def los_geometry(est, target):
    p, vg = est.p, est.vg
    V = float(np.hypot(*vg))
    chi = math.atan2(vg[1], vg[0])
    R_vec = target - p
    R = float(np.hypot(*R_vec))
    lam = math.atan2(R_vec[1], R_vec[0])
    return p, vg, V, chi, R_vec, R, lam


# =============================================================================
# SMC-RO guidance
# =============================================================================

class SMCROGuidance:
    name = "smc"

    def __init__(self, design, gp, phi_name, r_max_fn, obstacle_field=None):
        self.p = design
        self.gp = gp
        self.phi_name = phi_name
        self.Phi = make_phi(phi_name, gp.Gamma_max)
        self.r_max_fn = r_max_fn
        self.obs = obstacle_field
        self.T_floor = 0.0
        self.counters = dict(steps=0, an_clipped=0, env_conflict=0,
                             cbf_active=0, cbf_infeasible=0)

    # ------------------------------------------------------------------
    def init_stage(self, stage, est):
        """Freeze R0, V0 and derive b and R_th for this stage."""
        gp = self.gp
        R0 = float(np.linalg.norm(stage.target - est.p))
        stage.R0 = max(R0, 1e-3)
        V0 = max(est.V, gp.V_steer)
        if stage.kind in ("aim", "gate", "waypoint"):
            V0 = max(V0, stage.V_end)          # transit legs start at cruise speed
        stage.V0 = V0
        stage.b = min(gp.b_nom, envelope_b(self.p, stage.R0, stage.V0, stage.V_end))
        stage.R_th = self.switch_off_range(est.V, est.d_hat)

    def switch_off_range(self, V, d_hat):
        """R_th = Rth_factor * R*,  R* = V phi / (r_max(V) - k_e phi - |d_n|/V):
        the range at which the feasibility cap on eps reaches zero (Section 3.4)."""
        gp = self.gp
        V = max(V, gp.V_min)
        rmax = self.r_max_fn(V) * gp.rmax_margin
        dn = float(np.linalg.norm(d_hat)) if gp.use_dhat else 0.0
        den = rmax - gp.k_e * gp.phi - dn / V
        R_star = V * gp.phi / den if den > 1e-6 else math.inf
        return gp.Rth_factor * R_star

    # ------------------------------------------------------------------
    def step(self, est, stage, t):
        gp, dp = self.gp, self.p
        p, vg, V_true, chi, R_vec, R, lam = los_geometry(est, stage.target)
        V = max(V_true, gp.V_min)
        rmax = self.r_max_fn(V) * gp.rmax_margin

        # vortex bias from nearby obstacles
        bias, bias_rate, sig_obs = 0.0, 0.0, 0.0
        if self.obs is not None:
            bias, bias_rate, sig_obs = self.obs.vortex_bias(p, vg, R_vec, t, V, rmax)

        e_los = wrap(chi - lam)

        # terminal-course shaping: drive the LOS angle itself to chi_f
        if gp.k_f > 0 and stage.chi_f is not None:
            # obstacle avoidance has priority: fade the shaping out near obstacles
            w_sh = 1.0 - sig_obs
            raw = gp.k_f * wrap(lam - stage.chi_f)
            shape = max(-gp.shape_max, min(gp.shape_max, raw))
            lam_dot = -V_true * math.sin(e_los) / max(R, 1e-3)
            bias += w_sh * shape
            if abs(raw) < gp.shape_max:
                bias_rate += w_sh * gp.k_f * lam_dot
        e = wrap(e_los - bias)

        # slow disturbance in path axes
        tv = np.array([math.cos(chi), math.sin(chi)])
        nv = np.array([-tv[1], tv[0]])
        dh = est.d_hat if gp.use_dhat else np.zeros(2)
        d_t, d_n = float(dh @ tv), float(dh @ nv)

        # range-dependent coefficient with feasibility cap
        rho = min(max(R / stage.R0, 0.0), 1.0)
        los_term = V * math.sin(e_los) / max(R, 1e-3)
        eps_raw = gp.eps0 * self.Phi(rho)
        eps_cap = rmax - gp.k_e * abs(e) - abs(los_term) - abs(d_n) / V
        R_th = self.switch_off_range(V, dh)
        stage.R_th = R_th
        eps = 0.0 if R <= R_th else max(0.0, min(eps_raw, eps_cap))

        # turning command (closed form) and turning limit
        chi_dot = -(gp.k_e * e + eps * sat(e / gp.phi) + los_term - bias_rate)
        a_n_smc = V * chi_dot - d_n
        if R < gp.R_hold:
            a_n_smc = 0.0          # blind range: hold the course the boat already has
        a_n_max = V * rmax
        a_n = max(-a_n_max, min(a_n_max, a_n_smc))
        clipped = a_n != a_n_smc

        # along-track command: least effort + power inside envelope/thrust
        h = gp.h_G
        rho_plus = (R - V * h * math.cos(e_los)) / stage.R0
        Vl, Vu, VM = speed_envelope(rho_plus, stage.V0, stage.V_end, stage.b,
                                    gp.kappa, gp.dV, gp.V_steer)
        thr_lo, thr_hi = thrust_interval(dp, gp, est.u, est.v, est.r, self.T_floor)
        env_lo = (Vl - V_true) / gp.tau_V - d_t
        env_hi = (Vu - V_true) / gp.tau_V - d_t
        a_lo, a_hi = max(env_lo, thr_lo), min(env_hi, thr_hi)
        a_t0 = self._a_t_unconstrained(est.u)
        conflict = a_lo > a_hi
        if conflict:
            # envelope asks for more than the thruster can give: thrust wins
            a_t = thr_hi if env_lo > thr_hi else thr_lo
        else:
            a_t = min(max(a_t0, a_lo), a_hi)

        # safety filter
        cbf_active = cbf_inf = False
        if self.obs is not None:
            a_t, a_n, cbf_active, cbf_inf = self.obs.cbf_filter(
                a_t, a_n, p, vg, dh, t, V, rmax, thr_lo, thr_hi, env_lo, env_hi, a_n_max)

        c = self.counters
        c["steps"] += 1
        c["an_clipped"] += int(clipped)
        c["env_conflict"] += int(conflict)
        c["cbf_active"] += int(cbf_active)
        c["cbf_infeasible"] += int(cbf_inf)

        info = dict(e=e, e_los=e_los, R=R, lam=lam, bias=bias, eps=eps,
                    eps_raw=eps_raw, eps_cap=eps_cap, V=V_true, Vl=Vl, Vu=Vu, VM=VM,
                    a_lo=a_lo, a_hi=a_hi, clipped=clipped, conflict=conflict,
                    cbf=cbf_active, rmax=rmax)
        return a_t, a_n, info

    def _a_t_unconstrained(self, u):
        """Stationary point of a_t^2 + w_P P(T(a_t)); closed form for c_i = 0,
        bisection otherwise."""
        dp, gp = self.p, self.gp
        u = max(u, 0.0)
        if dp.c_i == 0.0:
            return -gp.w_P * dp.m_u * u / (2.0 * dp.eta0)

        def g(a):
            T = max(dp.m_u * a + dp.X_u * u, 1e-6)
            dP = u / dp.eta0 + 1.5 * dp.c_i * math.sqrt(T)
            return 2 * a + gp.w_P * dp.m_u * dP
        lo, hi = -5.0, 0.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if g(mid) > 0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)


# =============================================================================
# Baseline: pure-pursuit LOS guidance with a speed ramp
# =============================================================================

class LOSGuidance(SMCROGuidance):
    name = "los"

    def __init__(self, design, gp, r_max_fn, obstacle_field=None):
        super().__init__(design, gp, "constant", r_max_fn, obstacle_field)
        self.phi_name = "los_baseline"

    def step(self, est, stage, t):
        gp, dp = self.gp, self.p
        p, vg, V_true, chi, R_vec, R, lam = los_geometry(est, stage.target)
        V = max(V_true, gp.V_min)
        rmax = self.r_max_fn(V) * gp.rmax_margin
        bias = bias_rate = 0.0
        if self.obs is not None:
            bias, bias_rate, _ = self.obs.vortex_bias(p, vg, R_vec, t, V, rmax)
        e_los = wrap(chi - lam)
        e = wrap(e_los - bias)
        a_n_cmd = -V * gp.k_los * e
        a_n_max = V * rmax
        a_n = max(-a_n_max, min(a_n_max, a_n_cmd))
        V_d = stage.V_end + (stage.V0 - stage.V_end) * min(1.0, R / gp.R_slow)
        thr_lo, thr_hi = thrust_interval(dp, gp, est.u, est.v, est.r, self.T_floor)
        a_t = min(max((V_d - V_true) / gp.tau_V, thr_lo), thr_hi)
        cbf_active = cbf_inf = False
        if self.obs is not None:
            a_t, a_n, cbf_active, cbf_inf = self.obs.cbf_filter(
                a_t, a_n, p, vg, np.zeros(2), t, V, rmax, thr_lo, thr_hi,
                thr_lo, thr_hi, a_n_max)
        c = self.counters
        c["steps"] += 1
        c["an_clipped"] += int(a_n != a_n_cmd)
        c["cbf_active"] += int(cbf_active)
        c["cbf_infeasible"] += int(cbf_inf)
        info = dict(e=e, e_los=e_los, R=R, lam=lam, bias=bias, eps=0.0, eps_raw=0.0,
                    eps_cap=0.0, V=V_true, Vl=V_d, Vu=V_d, VM=V_d, a_lo=thr_lo,
                    a_hi=thr_hi, clipped=a_n != a_n_cmd, conflict=False,
                    cbf=cbf_active, rmax=rmax)
        return a_t, a_n, info
