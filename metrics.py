"""
metrics.py
==========
Performance metrics for one simulation run (Proposal Section 9):

  arrival position / course / heading / speed error at the final target
  gate offsets and course errors, docking contact
  ISC = integral of (a_t^2 + a_n^2) dt   (integral of squared control)
  L1 effort = integral of |a| dt,  electrical energy = integral of P dt
  minimum obstacle clearance, heading-tracking RMS and its wave-band part
  steering activity (RMS of delta_dot), success, compute time, check counters

Success = mission complete, every gate passed between its buoys, no hull
contact with any obstacle, final miss < 1 m and |heading error| <= 10 deg.
"""

import math
import numpy as np

from mission import Gate

HEADING_TOL_DEG = 10.0      # success needs the terminal heading within this


def _band_rms(x, t, w_center, rel=0.35):
    """RMS of x inside the band w_center*(1 +- rel) via FFT."""
    if len(x) < 64 or not np.isfinite(w_center) or w_center <= 0:
        return float("nan")
    dt = float(np.median(np.diff(t)))
    x = x - np.mean(x)
    X = np.fft.rfft(x)
    w = 2 * np.pi * np.fft.rfftfreq(len(x), dt)
    m = (w > w_center * (1 - rel)) & (w < w_center * (1 + rel))
    Xb = np.zeros_like(X)
    Xb[m] = X[m]
    xb = np.fft.irfft(Xb, len(x))
    return float(np.sqrt(np.mean(xb ** 2)))


def compute(res):
    L, ev = res.log, res.events
    out = dict(scenario=res.scenario, label=res.label, status=res.status)
    if len(L.get("t", [])) == 0:
        out["success"] = False
        return out
    t = L["t"]
    h = float(np.median(np.diff(t))) if len(t) > 1 else 0.02

    # ---------------- final target / dock
    fin = [e for e in ev if e["kind"] in ("final", "dock")]
    f = fin[-1] if fin else None
    out["t_arrival_s"] = f["t"] if f else float("nan")
    out["miss_m"] = f["miss"] if f else float("nan")
    out["lateral_m"] = f["lateral"] if f else float("nan")
    out["course_err_deg"] = f["chi_err"] if f else float("nan")
    out["heading_err_deg"] = f["psi_err"] if f else float("nan")
    out["speed_err_mps"] = f["speed_err"] if f else float("nan")
    contact = [e for e in ev if e["kind"] == "contact"]
    out["dock_contact_miss_m"] = contact[-1]["miss"] if contact else float("nan")
    out["dock_contact_heading_err_deg"] = contact[-1]["psi_err"] if contact else float("nan")
    out["dock_contact_speed_mps"] = contact[-1]["V"] if contact else float("nan")

    # ---------------- gates
    gates = [el for el in res.elements if isinstance(el, Gate)]
    gate_ev = [e for e in ev if e["kind"] == "gate"]
    passed = 0
    for g, e in zip(gates, gate_ev):
        if e["lateral"] <= 0.5 * g.width - 0.25:
            passed += 1
    out["gates_total"] = len(gates)
    out["gates_passed"] = passed
    out["gate_offset_mean_m"] = float(np.mean([e["lateral"] for e in gate_ev])) if gate_ev else float("nan")
    out["gate_course_err_mean_deg"] = float(np.mean([abs(e["chi_err"]) for e in gate_ev])) if gate_ev else float("nan")

    # ---------------- effort and energy
    a2 = L["a_t"] ** 2 + L["a_n"] ** 2
    out["ISC"] = float(np.sum(a2) * h)
    out["L1_effort"] = float(np.sum(np.sqrt(a2)) * h)
    out["energy_kJ"] = float(np.sum(L["power"]) * h / 1000.0)

    # ---------------- safety
    out["min_clearance_m"] = float(res.min_clearance) if math.isfinite(res.min_clearance) else float("nan")

    # ---------------- tracking and steering activity
    ep = np.array([(a - b + math.pi) % (2 * math.pi) - math.pi
                   for a, b in zip(L["psi"], L["psi_ref"])])
    m = np.isfinite(ep) & (t > 10.0)
    out["heading_track_rms_deg"] = float(np.degrees(np.sqrt(np.mean(ep[m] ** 2)))) if m.any() else float("nan")
    w_mean = float(np.nanmean(L["omega_true"][m])) if m.any() else float("nan")
    out["wave_band_rms_deg"] = float(np.degrees(_band_rms(ep[m], t[m], w_mean))) if w_mean > 0 else float("nan")
    out["delta_rate_rms_dps"] = float(np.degrees(np.sqrt(np.mean((np.diff(L["delta"]) / h) ** 2))))

    # ---------------- checks and timing
    c = res.counters
    n = max(c.get("steps", 1), 1)
    out["an_clipped_pct"] = 100.0 * c.get("an_clipped", 0) / n
    out["envelope_conflict_pct"] = 100.0 * c.get("env_conflict", 0) / n
    out["cbf_infeasible_steps"] = c.get("cbf_infeasible", 0)
    out["guid_ms_mean"] = res.timing["guid_mean_ms"]
    out["guid_ms_max"] = res.timing["guid_max_ms"]
    out["ctrl_ms_mean"] = res.timing["ctrl_mean_ms"]

    # ---------------- success
    ok = res.status == "complete"
    if out["gates_total"]:
        ok &= out["gates_passed"] == out["gates_total"]
    if math.isfinite(res.min_clearance):
        ok &= res.min_clearance > 0.0
    ok &= abs(out["miss_m"]) < 1.0 if f else False
    if f and np.isfinite(out["heading_err_deg"]):
        ok &= abs(out["heading_err_deg"]) <= HEADING_TOL_DEG
    out["success"] = bool(ok)
    return out


COLUMNS = ["scenario", "label", "status", "success", "t_arrival_s", "miss_m", "lateral_m",
           "course_err_deg", "heading_err_deg", "speed_err_mps", "gates_passed", "gates_total",
           "gate_offset_mean_m", "gate_course_err_mean_deg", "dock_contact_miss_m",
           "dock_contact_heading_err_deg", "dock_contact_speed_mps", "ISC", "L1_effort",
           "energy_kJ", "min_clearance_m", "heading_track_rms_deg", "wave_band_rms_deg",
           "delta_rate_rms_dps", "an_clipped_pct", "envelope_conflict_pct",
           "cbf_infeasible_steps", "guid_ms_mean", "guid_ms_max", "ctrl_ms_mean"]


def write_csv(rows, path, columns=None):
    cols = columns or COLUMNS
    cols = [c for c in cols if any(c in r for r in rows)] + \
           sorted({k for r in rows for k in r} - set(cols))
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            vals = []
            for c in cols:
                v = r.get(c, "")
                if isinstance(v, float):
                    vals.append(f"{v:.4g}")
                else:
                    vals.append(str(v))
            f.write(",".join(vals) + "\n")


def format_table(rows, cols, headers=None, fmt="{:.2f}"):
    headers = headers or cols
    data = []
    for r in rows:
        line = []
        for c in cols:
            v = r.get(c, "")
            line.append(fmt.format(v) if isinstance(v, float) else str(v))
        data.append(line)
    widths = [max(len(h), *(len(d[i]) for d in data)) for i, h in enumerate(headers)]
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    lines = ["| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |", sep]
    for d in data:
        lines.append("| " + " | ".join(x.ljust(w) for x, w in zip(d, widths)) + " |")
    return "\n".join(lines)
