"""
main.py
=======
Simulation study of the range-dependent sliding-mode guidance (SMC-RO) and
internal-model LQR control of the 2.1 m x 0.8 m single-hull boat.

Study (Proposal Section 9):
  0. Design report     linear model, turn capability, LQR stabilisability,
                       closed-loop bandwidth, timescale-separation check
  1. Nominal study     7 eps(R) functions + LOS baseline  x  E1, E2, E3
  2. Ablations (E2/E1) depth-adaptive omega_e vs deep-water vs fixed omega,
                       no oscillator, no integrator, no sideslip feedforward,
                       design model without Munk moment, aim point without
                       approach-angle shaping
  3. Monte Carlo       dispersed initial pose, hydrodynamics (+-20 %),
                       current direction, wave phase, sensor noise

Usage:
    python main.py                  # full study, 10 Monte Carlo runs per case
    python main.py --quick          # nominal study + ablations only
    python main.py --mc 30          # more Monte Carlo runs
    python main.py --scenarios E1 E3 --phis linear constant
Outputs go to ./results (CSV tables, PNG figures, summary.md).
"""

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from params import AllParams
from scenarios import get_scenario, apply_dispersion
from simulator import run
from guidance import PHI_NAMES
from controller import (linear_model, steady_turn_gains, r_max, heading_bandwidth,
                        controllability_rank, lqr_gain)
import metrics as M
import plotting as PL


# =============================================================================
# Worker (top level so it can be pickled for multiprocessing)
# =============================================================================

def _job(spec):
    key, phi, guidance, seed, changes, label, mc = spec
    P = AllParams().copy(**changes) if changes else AllParams()
    scn = get_scenario(key)
    truth = None
    if mc:
        rng = np.random.default_rng(10_000 + seed)
        scn = apply_dispersion(scn, rng)
        truth = P.boat.dispersed(rng, 0.2)
    res = run(scn, params=P, phi=phi, guidance=guidance, truth_boat=truth, seed=seed,
              label=label)
    row = M.compute(res)
    row["seed"] = seed
    keep = res if not mc else None          # MC: keep metrics only (memory)
    return row, keep


def run_jobs(specs, workers):
    if workers <= 1:
        return [_job(s) for s in specs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_job, specs, chunksize=1))


# =============================================================================
# 0. Design report
# =============================================================================

def design_report(P):
    p, gp, cp = P.boat, P.guid, P.ctrl
    lines = ["# Design report", ""]
    lines.append(f"Boat: m = {p.m} kg, I_z = {p.Iz} kg m^2, m_u = {p.m_u}, m_v = {p.m_v}, "
                 f"m_r = {p.m_r}, L = {p.L} m, T_max = {p.T_max} N, "
                 f"delta_max = {math.degrees(p.delta_max):.0f} deg, l_b = {p.l_b:.2f} m")
    lines.append("")
    lines.append("| U0 [m/s] | D (>0 straight-line stable) | G_r [1/s] | r_max [deg/s] | "
                 "turn radius [m] | heading bandwidth [rad/s] | guidance gain / bandwidth | "
                 "ctrb rank |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    g_in = gp.k_e + gp.eps0 / gp.phi
    for U in [0.45, 0.8, 1.2, 1.5, 2.0]:
        Gr, Gv, D = steady_turn_gains(p, U)
        rm = r_max(p, U)
        bw = heading_bandwidth(p, cp, U)
        rk, n = controllability_rank(p, U, 1.5)
        lines.append(f"| {U:.2f} | {D:.2f} | {Gr:.3f} | {math.degrees(rm):.1f} | {U / rm:.2f} | "
                     f"{bw:.2f} | {g_in / bw:.2f} | {rk}/{n} |")
    lines.append("")
    lines.append(f"Guidance gain inside the boundary layer k_e + eps0/phi = {g_in:.3f} rad/s. "
                 f"Assumption A1 asks for this to be well below the inner-loop bandwidth "
                 f"(ratio <= ~0.25 is comfortable).")
    A, B = linear_model(p, 1.5)
    lines += ["", "Linear model at U0 = 1.5 m/s:", "", "```",
              "A =", np.array2string(A, precision=3, suppress_small=True),
              "B =", np.array2string(B, precision=4, suppress_small=True), "```"]
    K = lqr_gain(p, cp, 1.5, 1.4)
    lines += ["", "LQR gain at U0 = 1.5 m/s, omega_e = 1.4 rad/s "
              "(columns: du, v, r, psi, xi_u, z1u, z2u, xi_psi, z1psi, z2psi):", "", "```",
              np.array2string(K, precision=2, suppress_small=True, max_line_width=140), "```"]
    return "\n".join(lines)


# =============================================================================
# Main study
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="SMC-RO guidance + IMP-LQR control study")
    ap.add_argument("--scenarios", nargs="+", default=["E1", "E2", "E3"])
    ap.add_argument("--phis", nargs="+", default=PHI_NAMES)
    ap.add_argument("--mc", type=int, default=10, help="Monte Carlo runs per (scenario, function)")
    ap.add_argument("--quick", action="store_true", help="skip Monte Carlo")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out = lambda name: os.path.join(args.out, name)
    P = AllParams()
    t_start = time.time()
    summary = []

    # ------------------------------------------------------------------ 0
    print("=" * 78)
    print("0. Design report")
    print("=" * 78)
    rep = design_report(P)
    print(rep)
    open(out("design_report.md"), "w").write(rep + "\n")
    PL.plot_phi_functions(P.guid, out("fig0_eps_functions.png"))
    summary += [rep, ""]

    # ------------------------------------------------------------------ 1
    print("\n" + "=" * 78)
    print("1. Nominal study: eps functions x environments")
    print("=" * 78)
    labels = list(args.phis) + ["los_baseline"]
    specs = []
    for key in args.scenarios:
        for phi in args.phis:
            specs.append((key, phi, "smc", 1, None, phi, False))
        specs.append((key, "constant", "los", 1, None, "los_baseline", False))
    t0 = time.time()
    outs = run_jobs(specs, args.workers)
    rows = [o[0] for o in outs]
    results = [o[1] for o in outs]
    print(f"   {len(specs)} runs in {time.time() - t0:.1f} s")
    M.write_csv(rows, out("nominal_results.csv"))

    cols = ["label", "success", "t_arrival_s", "miss_m", "course_err_deg", "heading_err_deg",
            "speed_err_mps", "ISC", "energy_kJ", "min_clearance_m", "heading_track_rms_deg"]
    hdr = ["function", "ok", "t [s]", "miss [m]", "course err [deg]", "heading err [deg]",
           "speed err [m/s]", "ISC", "energy [kJ]", "min clear [m]", "psi track RMS [deg]"]
    summary += ["# Nominal study", ""]
    for key in args.scenarios:
        rk = [r for r in rows if r["scenario"] == key]
        tab = M.format_table(rk, cols, hdr)
        title = get_scenario(key).title
        print(f"\n{title}\n{tab}")
        summary += [f"## {title}", "", tab, ""]
        if key == "E3":
            cols3 = ["label", "gates_passed", "gate_offset_mean_m", "gate_course_err_mean_deg",
                     "dock_contact_miss_m", "dock_contact_heading_err_deg",
                     "dock_contact_speed_mps", "cbf_infeasible_steps"]
            hdr3 = ["function", "gates passed", "gate offset [m]", "gate course err [deg]",
                    "dock contact miss [m]", "dock contact heading err [deg]",
                    "contact speed [m/s]", "CBF infeasible steps"]
            tab3 = M.format_table(rk, cols3, hdr3)
            print(tab3)
            summary += ["Course details:", "", tab3, ""]
        rs = [r for r in results if r.scenario == key]
        PL.plot_trajectories(rs, get_scenario(key), out(f"fig1_{key}_trajectories.png"))
        best = min(rk, key=lambda r: (not r["success"], abs(r.get("heading_err_deg", 99) if np.isfinite(r.get("heading_err_deg", np.nan)) else 99)))
        for r in rs:
            if r.label in ("quadratic_cubic", best["label"]):
                PL.plot_time_history(r, out(f"fig2_{key}_{r.label}_time_history.png"))

    PL.plot_metric_grid(
        rows, out("fig3_function_comparison.png"),
        [("heading_err_deg", "|terminal heading error| [deg]", True),
         ("miss_m", "terminal miss distance [m]", True),
         ("ISC", "ISC = integral of (a_t^2 + a_n^2) dt", False),
         ("energy_kJ", "electrical energy [kJ]", False),
         ("t_arrival_s", "arrival time [s]", False),
         ("delta_rate_rms_dps", "steering activity RMS(delta_dot) [deg/s]", False)],
        args.scenarios, labels)

    timing = M.format_table(
        [dict(item=f"{r['scenario']} {r['label']}", g=r["guid_ms_mean"], gm=r["guid_ms_max"],
              c=r["ctrl_ms_mean"]) for r in rows if r["label"] in ("quadratic_cubic", "los_baseline")],
        ["item", "g", "gm", "c"], ["run", "guidance mean [ms]", "guidance max [ms]", "control mean [ms]"],
        fmt="{:.3f}")
    summary += ["## Computation time per step (Python)", "", timing, ""]

    # ------------------------------------------------------------------ 2
    if not args.no_ablation:
        print("\n" + "=" * 78)
        print("2. Ablations")
        print("=" * 78)
        ref = "quadratic_cubic"
        abl = [
            ("full system (omega_e from depth)", "E2", {}),
            ("omega from deep-water k (ignores depth)", "E2", dict(nav=dict(omega_mode="deep"))),
            ("fixed omega_0 (ignores depth and speed)", "E2", dict(nav=dict(omega_mode="fixed"))),
            ("no wave oscillator (integrator only)", "E2", dict(ctrl=dict(use_oscillator=False))),
            ("no integrator (oscillator only)", "E2", dict(ctrl=dict(use_integrator=False))),
            ("no sideslip/current feedforward", "E2", dict(ctrl=dict(use_sideslip_ff=False))),
            ("design model without Munk moment", "E2", dict(ctrl=dict(design_munk=False))),
            ("full system", "E1", {}),
            ("aim point only, no approach shaping", "E1", dict(guid=dict(k_f=0.0))),
            ("no guidance disturbance estimate d_hat", "E2", dict(guid=dict(use_dhat=False))),
        ]
        specs = [(key, ref, "smc", 1, ch, name, False) for name, key, ch in abl]
        outs = run_jobs(specs, args.workers)
        arows = []
        for (name, key, _), (row, res) in zip(abl, outs):
            row["variant"] = name
            arows.append(row)
        M.write_csv(arows, out("ablation_results.csv"), ["variant"] + M.COLUMNS)
        tab = M.format_table(arows, ["scenario", "variant", "success", "miss_m", "heading_err_deg",
                                     "course_err_deg", "heading_track_rms_deg", "wave_band_rms_deg",
                                     "delta_rate_rms_dps", "energy_kJ"],
                             ["env", "variant", "ok", "miss [m]", "heading err [deg]",
                              "course err [deg]", "psi track RMS [deg]", "wave-band RMS [deg]",
                              "RMS delta_dot [deg/s]", "energy [kJ]"])
        print(tab)
        summary += ["# Ablations (function: quadratic-cubic)", "", tab, ""]
        wave = [o[1] for o in outs[:4]]
        PL.plot_wave_ablation(wave, ["depth-adaptive omega_e", "deep-water omega",
                                     "fixed omega_0", "no oscillator"],
                              out("fig4_E2_wave_rejection.png"))
        PL.plot_trajectories([outs[7][1], outs[8][1]], get_scenario("E1"),
                             out("fig5_E1_shaping_ablation.png"),
                             title="E1: aim point with and without approach-angle shaping")

    # ------------------------------------------------------------------ 3
    if not args.quick and args.mc > 0:
        print("\n" + "=" * 78)
        print(f"3. Monte Carlo: {args.mc} dispersed runs per case")
        print("=" * 78)
        specs = []
        for key in args.scenarios:
            for phi in args.phis:
                for s in range(args.mc):
                    specs.append((key, phi, "smc", s, None, phi, True))
            for s in range(args.mc):
                specs.append((key, "constant", "los", s, None, "los_baseline", True))
        t0 = time.time()
        outs = run_jobs(specs, args.workers)
        mrows = [o[0] for o in outs]
        print(f"   {len(specs)} runs in {time.time() - t0:.1f} s")
        M.write_csv(mrows, out("monte_carlo_results.csv"), ["seed"] + M.COLUMNS)
        stats = []
        for key in args.scenarios:
            for lab in labels:
                rr = [r for r in mrows if r["scenario"] == key and r["label"] == lab]
                if not rr:
                    continue
                def ms(k, absval=True):
                    v = np.array([abs(r[k]) if absval else r[k] for r in rr
                                  if isinstance(r.get(k), float) and np.isfinite(r[k])])
                    return (float(np.mean(v)), float(np.std(v))) if len(v) else (float("nan"),) * 2
                he, hs = ms("heading_err_deg")
                mi, mis = ms("miss_m")
                isc, iscs = ms("ISC", False)
                en, ens = ms("energy_kJ", False)
                cl = min((r["min_clearance_m"] for r in rr if np.isfinite(r["min_clearance_m"])),
                         default=float("nan"))
                stats.append(dict(scenario=key, label=lab,
                                  success=f"{100 * np.mean([r['success'] for r in rr]):.0f} %",
                                  he=f"{he:.1f} +- {hs:.1f}", mi=f"{mi:.2f} +- {mis:.2f}",
                                  isc=f"{isc:.1f} +- {iscs:.1f}", en=f"{en:.2f} +- {ens:.2f}",
                                  cl=cl))
        for key in args.scenarios:
            tab = M.format_table([s for s in stats if s["scenario"] == key],
                                 ["label", "success", "he", "mi", "isc", "en", "cl"],
                                 ["function", "success", "|heading err| [deg]", "miss [m]", "ISC",
                                  "energy [kJ]", "worst min clearance [m]"])
            print(f"\n{key}\n{tab}")
            summary += [f"# Monte Carlo {key} ({args.mc} runs per function, mean +- std)", "", tab, ""]
        PL.plot_monte_carlo(mrows, args.scenarios, labels, out("fig6_monte_carlo.png"))

    summary.insert(0, f"Study finished in {time.time() - t_start:.0f} s.\n")
    open(out("summary.md"), "w").write("\n".join(summary) + "\n")
    print(f"\nAll outputs written to {os.path.abspath(args.out)}  "
          f"({time.time() - t_start:.0f} s total)")


if __name__ == "__main__":
    main()
