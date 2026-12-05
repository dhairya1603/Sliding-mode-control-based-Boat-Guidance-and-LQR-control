"""
interface.py
============
Guidance-to-control translation (Proposal Section 5).

Guidance gives ground-frame accelerations (a_t, a_n) at 10 Hz. This block
keeps a reference ground speed V_ref and course chi_ref (integrated, so the
inner loop tracks a smooth trajectory instead of re-anchoring to noisy
measurements), and converts them at 50 Hz into water-relative references
and feedforward:

    V_ref_dot = a_t,     chi_ref_dot = r_ref = a_n / V
    v_w       = V_ref [cos chi_ref, sin chi_ref] - V_c_hat         (remove current)
    delta_ff  = r_ref / G_r,   v_ref = (G_v / G_r) r_ref,   beta = atan2(v_ref, u_ref)
    psi_ref   = atan2(v_w) - beta,   u_ref = |v_w| cos(beta)
    T_ff      = m_u u_ref_dot + X_u u_ref - m_v v_ref r_ref
"""

import math
import numpy as np

from params import wrap
from controller import steady_turn_gains


class ReferenceGenerator:
    def __init__(self, design, gp, cp, chi_dev_max=math.radians(25.0), V_dev_max=0.4):
        self.p = design
        self.gp = gp
        self.cp = cp
        self.chi_dev_max = chi_dev_max
        self.V_dev_max = V_dev_max
        self.V_ref = None
        self.chi_ref = None
        self.a_t = 0.0
        self.r_cmd = 0.0
        self.r_f = 0.0
        self.u_ref_prev = None
        self.ref = None
        self.ff = None

    def on_guidance(self, a_t, a_n, est):
        """Latch new guidance commands; keep the reference near the boat."""
        V, chi = est.V, est.chi
        if self.V_ref is None:
            self.V_ref, self.chi_ref = V, chi
        dchi = wrap(self.chi_ref - chi)
        if abs(dchi) > self.chi_dev_max:
            self.chi_ref = wrap(chi + math.copysign(self.chi_dev_max, dchi))
        self.V_ref = min(max(self.V_ref, V - self.V_dev_max), V + self.V_dev_max)
        self.a_t = a_t
        self.r_cmd = a_n / max(V, self.gp.V_min)

    def coast(self):
        self.a_t, self.r_cmd = 0.0, 0.0

    def step(self, dt, est):
        p, cp = self.p, self.cp
        self.V_ref = max(self.V_ref + self.a_t * dt, 0.0)
        # first-order smoothing of the 10 Hz turn-rate command
        self.r_f += (self.r_cmd - self.r_f) * min(1.0, dt / max(cp.tau_r_ref, dt))
        self.chi_ref = wrap(self.chi_ref + self.r_f * dt)

        Vc = est.Vc
        vw = self.V_ref * np.array([math.cos(self.chi_ref), math.sin(self.chi_ref)]) - Vc
        Uw = float(np.hypot(*vw))
        r_ref = self.r_f
        U0 = max(Uw, self.gp.V_steer)
        Gr, Gv, _ = steady_turn_gains(p, U0, cp.design_munk)
        if cp.use_sideslip_ff:
            v_ref = (Gv / Gr) * r_ref
            beta = math.atan2(v_ref, max(Uw, 1e-3))
        else:
            v_ref, beta = 0.0, 0.0
        u_ref = Uw * math.cos(beta)
        psi_ref = wrap(math.atan2(vw[1], vw[0]) - beta)

        if self.u_ref_prev is None:
            self.u_ref_prev = u_ref
        u_dot = (u_ref - self.u_ref_prev) / dt
        u_dot = max(-1.0, min(1.0, u_dot))
        self.u_ref_prev = u_ref

        T_ff = p.m_u * u_dot + p.X_u * u_ref - p.m_v * v_ref * r_ref
        delta_ff = r_ref / Gr
        T_ff = min(max(T_ff, p.T_min), p.T_max)
        delta_ff = min(max(delta_ff, -p.delta_max), p.delta_max)

        self.ref = dict(u_ref=u_ref, v_ref=v_ref, r_ref=r_ref, psi_ref=psi_ref,
                        V_ref=self.V_ref, chi_ref=self.chi_ref)
        self.ff = dict(T_ff=T_ff, delta_ff=delta_ff)
        return self.ref, self.ff
