"""
mission.py
==========
Mission manager: turns the course (gates, marks, targets, dock) into a
sequence of guidance stages and switches between them (Proposal Section 4.1).

Terminal heading via an aim point:
    chi_f from psi_f and the current:  chi_f = atan2(u_f sin psi_f + V_cy, u_f cos psi_f + V_cx)
    p_A = r_f - d_A [cos chi_f, sin chi_f]
Stage A steers to p_A, stage B to r_f. A stage ends when the boat is within
r_tol of its target or crosses the line through the target normal to chi_f.

Docking: the final stage ends at V_f = V_steer, then thrust is cut and the
boat coasts m_u V_f / X_u metres; the dock target is pulled back by that.
"""

import math
from dataclasses import dataclass, field
import numpy as np

from params import wrap, unit, cross2


# =============================================================================
# Course elements
# =============================================================================

@dataclass
class Gate:
    left: tuple                 # buoy on the boat's port side when passing
    right: tuple                # buoy on the starboard side
    V_transit: float = 1.5
    aim: bool = True
    name: str = "gate"

    @property
    def center(self):
        return 0.5 * (np.array(self.left) + np.array(self.right))

    @property
    def chi(self):
        d = np.array(self.right) - np.array(self.left)
        return wrap(math.atan2(d[1], d[0]) - math.pi / 2)

    @property
    def width(self):
        return float(np.linalg.norm(np.array(self.right) - np.array(self.left)))


@dataclass
class Waypoint:
    pos: tuple
    V_end: float = 1.5
    r_tol: float = 2.0
    name: str = "waypoint"


@dataclass
class Target:
    """Terminal target with required heading psi_f and speed V_f.
    dock=True: cut thrust on arrival and coast to the dock point."""
    pos: tuple
    psi_f: float
    V_f: float = 0.6
    r_tol: float = 0.5
    aim: bool = True
    dock: bool = False
    name: str = "target"


@dataclass
class Stage:
    target: np.ndarray
    V_end: float
    r_tol: float
    chi_f: float = None          # required course at the end (None: free)
    psi_f: float = None          # required heading (for metrics)
    kind: str = "waypoint"       # aim | gate | waypoint | final | dock
    name: str = ""
    element: int = 0
    true_point: np.ndarray = None  # e.g. the dock point before pull-back
    # terminal-heading bookkeeping: chi_f and the target are refreshed with
    # the latest current estimate (chi_f depends on V_c)
    psi_spec: float = None
    u_f: float = 0.0
    coast_dist: float = 0.0
    d_A: float = 0.0
    # set at activation
    R0: float = 1.0
    V0: float = 1.0
    b: float = 9.0
    R_star: float = 0.0
    R_th: float = 0.0
    t_start: float = 0.0
    p_start: np.ndarray = None
    R_min: float = math.inf


# =============================================================================
# Mission manager
# =============================================================================

class MissionManager:
    def __init__(self, elements, design, gp, r_max_fn):
        self.elements = list(elements)
        self.p = design
        self.gp = gp
        self.r_max_fn = r_max_fn
        self.queue = []
        self.ei = -1
        self.stage = None
        self.events = []
        self.mode = "guide"          # guide | coast | done
        self.coast_t0 = None

    # ----------------------------------------------------------- expansion
    def _orbit_radius(self, V):
        return V / max(self.r_max_fn(V) * self.gp.rmax_margin, 1e-3)

    def _expand(self, el, est):
        gp = self.gp
        Vc = est.Vc
        stages = []
        if isinstance(el, Gate):
            chi_f = el.chi
            r_tol = 0.3          # a gate is passed when the boat crosses its line
            if el.aim:
                dA = max(gp.d_A, 4 * self._orbit_radius(el.V_transit))
                pA = el.center - dA * unit(chi_f)
                stages.append(Stage(pA, el.V_transit, gp.R_sw, chi_f, None, "aim",
                                    el.name + " aim"))
            stages.append(Stage(el.center, el.V_transit, r_tol, chi_f, None, "gate", el.name))
        elif isinstance(el, Waypoint):
            stages.append(Stage(np.array(el.pos, float), el.V_end, el.r_tol, None, None,
                                "waypoint", el.name))
        elif isinstance(el, Target):
            Vf = max(el.V_f, gp.V_steer)
            pt = np.array(el.pos, float)
            coast = (self.p.m_u * Vf / self.p.X_u) if el.dock else 0.0
            dA = max(gp.d_A, 4 * self._orbit_radius(gp.V_cruise)) if el.aim else 0.0
            if el.aim:
                stages.append(Stage(pt.copy(), gp.V_cruise, gp.R_sw, 0.0, None, "aim",
                                    el.name + " aim", true_point=pt, psi_spec=el.psi_f,
                                    u_f=Vf, coast_dist=coast, d_A=dA))
            stages.append(Stage(pt.copy(), Vf, el.r_tol, 0.0, el.psi_f,
                                "dock" if el.dock else "final", el.name, true_point=pt,
                                psi_spec=el.psi_f, u_f=Vf, coast_dist=coast))
            for s in stages:
                self._refresh(s, Vc)
        for s in stages:
            s.element = self.ei
        return stages

    @staticmethod
    def _refresh(s, Vc, u_now=None):
        """chi_f = atan2(u_f sin psi_f + V_cy, u_f cos psi_f + V_cx); dock target
        pulled back by the coasting distance; aim point d_A before it."""
        if s.psi_spec is None:
            return
        uf = s.u_f if u_now is None else max(u_now, 0.2)
        s.chi_f = math.atan2(uf * math.sin(s.psi_spec) + Vc[1],
                             uf * math.cos(s.psi_spec) + Vc[0])
        base = s.true_point - s.coast_dist * unit(s.chi_f)
        s.target = base - s.d_A * unit(s.chi_f) if s.kind == "aim" else base

    def _next_stage(self, est, t, guidance):
        while not self.queue:
            self.ei += 1
            if self.ei >= len(self.elements):
                self.stage = None
                return None
            self.queue = self._expand(self.elements[self.ei], est)
        self.stage = self.queue.pop(0)
        self._refresh(self.stage, est.Vc)
        self.stage.t_start = t
        self.stage.p_start = est.p.copy()
        guidance.init_stage(self.stage, est)
        return self.stage

    # -------------------------------------------------------------- update
    def update(self, est, t, guidance, truth):
        """Advance stages. Returns the active stage (or None when coasting/done).
        truth: dict with true p, vg, psi, V for recording arrival events."""
        if self.mode != "guide":
            return None
        if self.stage is None:
            return self._next_stage(est, t, guidance)
        s = self.stage
        self._refresh(s, est.Vc)
        R_vec = s.target - est.p
        R = float(np.hypot(*R_vec))
        s.R_min = min(s.R_min, R)
        if s.chi_f is not None:
            crossed = float((est.p - s.target) @ unit(s.chi_f)) >= 0.0
        else:
            d0 = s.target - s.p_start
            crossed = float((est.p - s.target) @ d0) >= 0.0
        # a line crossing only counts once the boat is genuinely close
        # (guards against a noisy chi_f right after start-up)
        crossed = crossed and R < max(0.5 * s.R0, 3.0 * s.r_tol + 2.0)
        if R <= s.r_tol or crossed:
            self._record(s, t, truth)
            if s.kind == "dock":
                self.mode = "coast"
                self.coast_t0 = t
                self.coast_best = (math.inf, t, dict(truth))
                return None
            nxt = self._next_stage(est, t, guidance)
            if nxt is None:
                self.mode = "done"
            return nxt
        return s

    def _record(self, s, t, truth):
        p = truth["p"]
        ref = s.target
        off = p - ref
        lateral = abs(cross2(unit(s.chi_f), off)) if s.chi_f is not None else float(np.hypot(*off))
        ev = dict(t=t, name=s.name, kind=s.kind, element=s.element,
                  miss=float(np.hypot(*off)), lateral=lateral,
                  V=truth["V"], V_end=s.V_end,
                  speed_err=truth["V"] - s.V_end,
                  chi=truth["chi"], psi=truth["psi"],
                  chi_err=math.degrees(wrap(truth["chi"] - s.chi_f)) if s.chi_f is not None else float("nan"),
                  psi_err=math.degrees(wrap(truth["psi"] - s.psi_f)) if s.psi_f is not None else float("nan"),
                  duration=t - s.t_start, R0=s.R0, R_th=s.R_th)
        self.events.append(ev)

    def finish_coast(self, t, truth):
        """Record the docking rest pose against the true dock point."""
        s = self.stage
        p = truth["p"]
        ev = dict(t=t, name=s.name + " contact", kind="contact", element=s.element,
                  miss=float(np.hypot(*(p - s.true_point))),
                  lateral=abs(cross2(unit(s.chi_f), p - s.true_point)),
                  V=truth["V"], V_end=0.0, speed_err=truth["V"],
                  chi=truth["chi"], psi=truth["psi"], chi_err=float("nan"),
                  psi_err=math.degrees(wrap(truth["psi"] - s.psi_f)),
                  duration=t - self.coast_t0, R0=0.0, R_th=0.0)
        self.events.append(ev)
        self.mode = "done"
        self.t_contact = t

    @property
    def n_stages_total(self):
        return None
