"""
simulator.py
============
Closed-loop simulation of the full GNC stack (Proposal Section 8):

  plant (RK4, 100 Hz)  <- environment (current, wind, waves over depth)
  navigation (sensors + EKF, 50 Hz)
  mission manager + SMC-RO guidance (10 Hz)
  reference generator + IMP-LQR control (50 Hz)

run() returns a SimResult with logs, mission events and counters.
"""

import math
import time
from dataclasses import dataclass, field
import numpy as np

from params import AllParams, wrap
from boat_dynamics import BoatPlant
from navigation import Navigator
from guidance import SMCROGuidance, LOSGuidance
from obstacles import ObstacleField
from mission import MissionManager
from interface import ReferenceGenerator
from controller import IMPLQR, r_max


@dataclass
class SimResult:
    scenario: str
    label: str
    log: dict
    events: list
    counters: dict
    status: str
    t_end: float
    min_clearance: float
    timing: dict
    obstacles: list
    elements: list
    params: AllParams = None
    meta: dict = field(default_factory=dict)


LOG_KEYS = ["t", "x", "y", "psi", "u", "v", "r", "T", "delta", "T_cmd", "delta_cmd",
            "x_hat", "y_hat", "psi_hat", "u_hat", "chi_hat", "V_hat", "Vcx_hat", "Vcy_hat",
            "u_ref", "v_ref", "r_ref", "psi_ref", "V_ref", "chi_ref", "T_ff", "delta_ff",
            "V", "chi", "R", "e", "eps", "eps_cap", "Vl", "Vu", "VM", "a_t", "a_n",
            "omega_true", "omega_hat", "depth", "Xd", "Yd", "Nd", "stage", "clearance",
            "power", "bias", "cbf"]


def run(scn, params=None, phi="quadratic_cubic", guidance="smc", truth_boat=None,
        seed=0, label=None, verbose=False):
    P = params if params is not None else AllParams()
    design = P.boat
    truth = truth_boat if truth_boat is not None else design
    gp, cp, npar, sp = P.guid, P.ctrl, P.nav, P.sim
    rng = np.random.default_rng(seed)

    env = scn.make_env()
    x0, y0, psi0, u0 = scn.x0
    plant = BoatPlant(truth, x0, y0, psi0, u0)
    nav = Navigator(design, npar, env.waves, rng, plant, env, cp.h_C)

    munk = cp.design_munk
    rmax_fn = lambda V: r_max(design, V, munk)
    obs_field = ObstacleField(scn.obstacles, design.l_b, gp) if scn.obstacles else None
    if guidance == "los":
        guid = LOSGuidance(design, gp, rmax_fn, obs_field)
    else:
        guid = SMCROGuidance(design, gp, phi, rmax_fn, obs_field)
    guid.T_floor = cp.T_floor
    mission = MissionManager(scn.elements, design, gp, rmax_fn)
    refgen = ReferenceGenerator(design, gp, cp)
    ctrl = IMPLQR(design, cp)

    dt = sp.dt
    n_ctrl = int(round(cp.h_C / dt))
    n_guid = int(round(gp.h_G / dt))
    n_max = int(round(scn.t_max / dt))

    log = {k: [] for k in LOG_KEYS}
    T_cmd, d_cmd = design.X_u * u0, 0.0
    a_t = a_n = 0.0
    a_cmd_earth = np.zeros(2)
    ginfo = dict(e=0.0, R=0.0, eps=0.0, eps_cap=0.0, Vl=0.0, Vu=0.0, VM=0.0, bias=0.0, cbf=False)
    stage = None
    est = None
    status = "timeout"
    min_clear = math.inf
    t_guid, t_ctrl = [], []
    dist = (0.0, 0.0, 0.0)

    for k in range(n_max):
        t = k * dt
        xs = plant.s

        if k % n_ctrl == 0:
            # ---------------- navigation
            est = nav.update(t, plant, env, xs[6], xs[7], a_cmd_earth)
            vg_true = plant.ground_velocity(env.current)
            truth_now = dict(p=plant.pos, V=float(np.hypot(*vg_true)),
                             chi=math.atan2(vg_true[1], vg_true[0]), psi=xs[2])

            # ---------------- guidance (10 Hz)
            if k % n_guid == 0 and mission.mode == "guide":
                stage = mission.update(est, t, guid, truth_now)
                if stage is not None:
                    t0 = time.perf_counter()
                    a_t, a_n, ginfo = guid.step(est, stage, t)
                    t_guid.append(time.perf_counter() - t0)
                    refgen.on_guidance(a_t, a_n, est)
                    chi = est.chi
                    a_cmd_earth = (a_t * np.array([math.cos(chi), math.sin(chi)])
                                   + a_n * np.array([-math.sin(chi), math.cos(chi)]))
                elif mission.mode == "coast":
                    refgen.coast()
                    a_t = a_n = 0.0
                    a_cmd_earth = np.zeros(2)

            # ---------------- control (50 Hz)
            if mission.mode == "guide" and refgen.V_ref is not None:
                t0 = time.perf_counter()
                ref, ff = refgen.step(cp.h_C, est)
                T_cmd, d_cmd, cinfo = ctrl.step(est, ref, ff, est.omega_e)
                t_ctrl.append(time.perf_counter() - t0)
            elif mission.mode == "coast":
                # thrust cut: the boat coasts onto the dock. "Contact" is the
                # closest approach to the true dock point during the coast.
                T_cmd, d_cmd = 0.0, 0.0
                dock_d = float(np.hypot(*(plant.pos - mission.stage.true_point)))
                if dock_d <= mission.coast_best[0]:
                    mission.coast_best = (dock_d, t, dict(truth_now))
                passed = dock_d > mission.coast_best[0] + 0.05
                if passed or abs(xs[3]) < 0.05 or t - mission.coast_t0 > sp.coast_time_max:
                    _, tb, tr = mission.coast_best
                    mission.finish_coast(tb, tr)
            if mission.mode == "done":
                status = "complete"
                _record(log, t, plant, est, refgen, ginfo, a_t, a_n, T_cmd, d_cmd,
                        env, nav, dist, mission, obs_field, design, truth)
                break

            # ---------------- logging
            clear = (obs_field.clearance(plant.pos, t, xs[2], truth.length, truth.beam)
                     if obs_field else math.inf)
            min_clear = min(min_clear, clear)
            if refgen.ref is not None:
                _record(log, t, plant, est, refgen, ginfo, a_t, a_n, T_cmd, d_cmd,
                        env, nav, dist, mission, obs_field, design, truth, clear)

        # ---------------- environment + plant (100 Hz)
        dist = env.forces(xs[0], xs[1], xs[2])
        env.advance(dt, xs[0], xs[1], xs[2], xs[3])
        plant.step(dt, T_cmd, d_cmd, dist, env.current)

        if not all(map(math.isfinite, plant.s)):
            status = "diverged"
            break

    t_end = k * dt
    out = {kk: np.array(vv, dtype=float) for kk, vv in log.items()}
    timing = dict(guid_mean_ms=1e3 * float(np.mean(t_guid)) if t_guid else float("nan"),
                  guid_max_ms=1e3 * float(np.max(t_guid)) if t_guid else float("nan"),
                  ctrl_mean_ms=1e3 * float(np.mean(t_ctrl)) if t_ctrl else float("nan"))
    if verbose:
        print(f"[{scn.key} | {label or phi}] {status} at t = {t_end:.1f} s, "
              f"{len(mission.events)} events, min clearance {min_clear:.2f} m")
    return SimResult(scn.key, label or (phi if guidance == "smc" else "los_baseline"),
                     out, mission.events, dict(guid.counters), status, t_end, min_clear,
                     timing, scn.obstacles, scn.elements, P,
                     meta=dict(n_elements=len(scn.elements), phi=phi, guidance=guidance))


def _record(log, t, plant, est, refgen, g, a_t, a_n, T_cmd, d_cmd, env, nav, dist,
            mission, obs_field, design, truth, clear=math.inf):
    x, y, psi, u, v, r, T, delta = plant.s
    vg = plant.ground_velocity(env.current)
    ref = refgen.ref or {}
    ff = refgen.ff or {}
    power = max(T, 0.0) * max(u, 0.0) / truth.eta0 + truth.c_i * max(T, 0.0) ** 1.5
    vals = dict(t=t, x=x, y=y, psi=psi, u=u, v=v, r=r, T=T, delta=delta, T_cmd=T_cmd,
                delta_cmd=d_cmd, x_hat=est.x, y_hat=est.y, psi_hat=est.psi, u_hat=est.u,
                chi_hat=est.chi, V_hat=est.V,
                Vcx_hat=est.Vc[0], Vcy_hat=est.Vc[1],
                u_ref=ref.get("u_ref", np.nan), v_ref=ref.get("v_ref", np.nan),
                r_ref=ref.get("r_ref", np.nan), psi_ref=ref.get("psi_ref", np.nan),
                V_ref=ref.get("V_ref", np.nan), chi_ref=ref.get("chi_ref", np.nan),
                T_ff=ff.get("T_ff", np.nan), delta_ff=ff.get("delta_ff", np.nan),
                V=float(np.hypot(*vg)), chi=math.atan2(vg[1], vg[0]),
                R=g.get("R", np.nan), e=g.get("e", np.nan), eps=g.get("eps", np.nan),
                eps_cap=g.get("eps_cap", np.nan), Vl=g.get("Vl", np.nan),
                Vu=g.get("Vu", np.nan), VM=g.get("VM", np.nan), a_t=a_t, a_n=a_n,
                omega_true=env.omega_e, omega_hat=est.omega_e, depth=env.depth(x, y),
                Xd=dist[0], Yd=dist[1], Nd=dist[2],
                stage=len(mission.events), clearance=clear, power=power,
                bias=g.get("bias", 0.0), cbf=float(g.get("cbf", False)))
    for kk, vv in vals.items():
        log[kk].append(vv)
