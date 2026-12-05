"""
plotting.py
===========
Figures for the simulation study. Plots use the North-East convention:
East on the horizontal axis, North on the vertical axis.

Colour rule: each guidance variant keeps one fixed colour in every figure
(identity follows the entity, not its rank).
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from guidance import make_phi, PHI_NAMES
from mission import Gate, Target, Waypoint

# Categorical palette, fixed order (validated default palette, light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
LABELS = PHI_NAMES + ["los_baseline"]
COLOR = {name: SERIES[i] for i, name in enumerate(LABELS)}
NICE = {"constant": "1 constant", "linear": "2 linear", "quadratic": "3 quadratic",
        "cubic": "4 cubic", "exponential": "5 exponential",
        "quadratic_cubic": "6 quadratic-cubic", "terminal_rigid": "7 terminal-rigid",
        "los_baseline": "LOS baseline"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
OBST, GATE = "#52514e", "#0b0b0b"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#b8b7b1", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "lines.linewidth": 1.6,
})


def _color(label, i=0):
    return COLOR.get(label, SERIES[i % len(SERIES)])


# =============================================================================
# 1. The seven eps(R) functions and the feasibility cap
# =============================================================================

def plot_phi_functions(gp, path):
    rho = np.linspace(0.0, 1.0, 400)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name in PHI_NAMES:
        Phi = make_phi(name, gp.Gamma_max)
        ax[0].plot(rho, [Phi(r) for r in rho], color=COLOR[name], label=NICE[name])
    ax[0].set_xlabel("normalised range  rho = R / R0")
    ax[0].set_ylabel("Phi(rho)   (eps = eps0 * Phi)")
    ax[0].set_title("Seven range-dependent shaping functions")
    ax[0].set_ylim(0, gp.Gamma_max + 0.2)
    ax[0].invert_xaxis()
    ax[0].legend(fontsize=8, ncol=2)

    # cap at cruise conditions for three heading errors
    from controller import r_max
    from params import BoatParams
    p = BoatParams()
    V = 1.4
    rmax = r_max(p, V) * gp.rmax_margin
    R = np.linspace(0.5, 60, 400)
    for k, e_deg in enumerate([5, 20, 45]):
        e = math.radians(e_deg)
        cap = rmax - gp.k_e * e - V * abs(math.sin(e)) / R
        ax[1].plot(R, np.maximum(cap, 0), color=SERIES[k], label=f"eps_cap, |e| = {e_deg} deg")
    ax[1].axhline(gp.eps0, color=INK2, lw=1, ls="--")
    ax[1].text(58, gp.eps0 + 0.01, "eps0", color=INK2, ha="right")
    ax[1].set_xlabel("range to target R [m]")
    ax[1].set_ylabel("admissible eps [rad/s]")
    ax[1].set_title(f"Feasibility cap shrinks near the target (V = {V} m/s)")
    ax[1].invert_xaxis()
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
# 2. Trajectories
# =============================================================================

def _draw_course(ax, scn, t_marks=()):
    for o in scn.obstacles:
        if o.kind == "otter":
            ts = list(t_marks) or [o.t_go]
            for k, tt in enumerate(ts):
                c = o.center(tt)
                ax.add_patch(Circle((c[1], c[0]), o.radius, color=OBST, alpha=0.35 + 0.5 * k / max(len(ts), 1)))
            c0, c1 = o.center(ts[0]), o.center(ts[-1])
            ax.annotate("", xy=(c1[1], c1[0]), xytext=(c0[1], c0[0]),
                        arrowprops=dict(arrowstyle="->", color=OBST, lw=1))
            ax.text(c0[1] + 1.5, c0[0] + 1.5, "Otter", color=INK2, fontsize=8)
        else:
            c = o.center(0)
            ax.add_patch(Circle((c[1], c[0]), max(o.radius, 0.6), color=OBST))
            if o.kind == "mark":
                ax.text(c[1] + 2, c[0], o.name, color=INK2, fontsize=8, va="center")
    for el in scn.elements:
        if isinstance(el, Gate):
            l, r = np.array(el.left), np.array(el.right)
            ax.plot([l[1], r[1]], [l[0], r[0]], color=GATE, lw=0.8, ls=":")
            ax.text(r[1] + 2, r[0], el.name, color=INK2, fontsize=8, va="center")
        elif isinstance(el, Target):
            p = np.array(el.pos)
            d = 6 * np.array([math.cos(el.psi_f), math.sin(el.psi_f)])
            ax.annotate("", xy=(p[1] + d[1], p[0] + d[0]), xytext=(p[1], p[0]),
                        arrowprops=dict(arrowstyle="->", color=GATE, lw=1.2))
            ax.plot(p[1], p[0], marker="*", color=GATE, ms=11, ls="none")
            ax.text(p[1] + 2, p[0] - 4, f"{el.name}\npsi_f = {math.degrees(el.psi_f):.0f} deg",
                    color=INK2, fontsize=8)
        elif isinstance(el, Waypoint):
            p = np.array(el.pos)
            ax.plot(p[1], p[0], marker="x", color=GATE, ms=7, ls="none")
    x0 = scn.x0
    ax.plot(x0[1], x0[0], marker="o", color=GATE, ms=6, ls="none")
    ax.text(x0[1] + 2, x0[0], "start", color=INK2, fontsize=8)


def plot_trajectories(results, scn, path, title=None):
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    if scn.waves is not None:
        xs = np.linspace(-10, max(r.log["x"].max() for r in results) + 15, 120)
        hs = np.array([scn.depth(x, 0) for x in xs])
        ys = ax.get_xlim()
        allx = np.concatenate([r.log["y"] for r in results])
        Y, X = np.meshgrid(np.linspace(allx.min() - 15, allx.max() + 15, 2), xs)
        H = np.repeat(hs[:, None], 2, axis=1)
        cs = ax.contourf(Y, X, H, levels=12, cmap="Blues", alpha=0.35)
        cb = fig.colorbar(cs, ax=ax, shrink=0.6, pad=0.02)
        cb.set_label("water depth [m]", color=INK2)
    t_otter = []
    if any(o.kind == "otter" for o in scn.obstacles):
        t_otter = list(np.arange(scn.obstacles[-1].t_go, scn.obstacles[-1].t_go + 40, 8))
    _draw_course(ax, scn, t_otter)
    for i, r in enumerate(results):
        L = r.log
        ok = "" if r.status == "complete" else f" ({r.status})"
        ax.plot(L["y"], L["x"], color=_color(r.label, i), lw=1.4, label=NICE.get(r.label, r.label) + ok)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title(title or scn.title)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
# 3. Time history of one run
# =============================================================================

def plot_time_history(res, path):
    L = res.log
    t = L["t"]
    fig, ax = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    c1, c2, c3 = SERIES[0], SERIES[1], SERIES[2]
    sw = [e["t"] for e in res.events]

    a = ax[0, 0]
    a.plot(t, L["R"], color=c1)
    a.set_ylabel("range to active target R [m]", color=INK2)
    a2 = a.twinx()
    a2.plot(t, L["eps"], color=c2, lw=1.2, label="eps(R)")
    a2.plot(t, np.clip(L["eps_cap"], 0, None), color=c2, lw=0.8, ls=":", label="eps_cap")
    a2.set_ylabel("eps [rad/s]", color=c2)
    a2.grid(False)
    a2.legend(fontsize=8, loc="upper right")
    a.set_title("Range and range-dependent coefficient")

    a = ax[0, 1]
    a.fill_between(t, L["Vl"], L["Vu"], color=c1, alpha=0.15, lw=0, label="speed envelope [V_l, V_u]")
    a.plot(t, L["V"], color=c1, label="ground speed V")
    a.plot(t, L["V_ref"], color=c2, lw=1, ls="--", label="reference V_ref")
    a.set_ylabel("speed [m/s]")
    a.set_title("Speed inside the range-based envelope")
    a.legend(fontsize=8)

    a = ax[1, 0]
    a.plot(t, np.degrees(L["e"]), color=c1)
    a.set_ylabel("heading error e [deg]")
    a.set_ylim(-60, 60)
    a.set_title("Signed heading error (sliding variable)")

    a = ax[1, 1]
    a.plot(t, np.degrees(L["psi"]), color=c1, label="heading psi")
    a.plot(t, np.degrees(L["psi_ref"]), color=c2, lw=1, ls="--", label="psi_ref")
    a.plot(t, np.degrees(L["chi"]), color=c3, lw=1, label="course chi")
    a.set_ylabel("angle [deg]")
    a.set_title("Inner loop: heading tracking")
    a.legend(fontsize=8)

    a = ax[2, 0]
    a.plot(t, L["T"], color=c1, label="thrust T [N]")
    a.set_ylabel("thrust [N]")
    a2 = a.twinx()
    a2.plot(t, np.degrees(L["delta"]), color=c2, lw=0.8, label="delta [deg]")
    a2.set_ylabel("thrust angle delta [deg]", color=c2)
    a2.grid(False)
    a.set_title("Actuator commands")
    a.set_xlabel("time [s]")

    a = ax[2, 1]
    if np.nanmax(L["omega_true"]) > 0:
        a.plot(t, L["omega_true"], color=c1, label="true omega_e")
        a.plot(t, L["omega_hat"], color=c2, lw=1, ls="--", label="estimated omega_e (controller)")
        a.set_ylabel("encounter frequency [rad/s]")
        a2 = a.twinx()
        a2.plot(t, L["depth"], color=INK2, lw=0.8)
        a2.set_ylabel("depth [m]", color=INK2)
        a2.grid(False)
        a.legend(fontsize=8, loc="lower left")
        a.set_title("Depth-dependent encounter frequency")
    else:
        a.plot(t, L["a_n"], color=c1, label="a_n (turning)")
        a.plot(t, L["a_t"], color=c2, label="a_t (along track)")
        a.set_ylabel("guidance acceleration [m/s^2]")
        a.legend(fontsize=8)
        a.set_title("Guidance accelerations")
    a.set_xlabel("time [s]")
    for row in ax:
        for a in row:
            for s in sw:
                a.axvline(s, color=GRID, lw=1)
    fig.suptitle(f"{res.scenario}: {NICE.get(res.label, res.label)}", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
# 4. Comparison of the seven functions across environments
# =============================================================================

def plot_metric_grid(rows, path, metrics, envs, labels):
    """Small multiples: one panel per metric, x = guidance variant, one dot
    per environment (shape encodes the environment)."""
    n = len(metrics)
    ncol = 2
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.0 * nrow))
    axes = np.atleast_1d(axes).ravel()
    markers = {"E1": "o", "E2": "s", "E3": "D"}
    shade = {"E1": INK, "E2": INK2, "E3": "#9a9890"}
    for ax, (key, title, use_abs) in zip(axes, metrics):
        for k, env in enumerate(envs):
            ys = []
            for lab in labels:
                r = next((r for r in rows if r["scenario"] == env and r["label"] == lab), None)
                v = r.get(key, float("nan")) if r else float("nan")
                ys.append(abs(v) if use_abs and isinstance(v, float) else v)
            x = np.arange(len(labels)) + (k - 1) * 0.18
            ax.scatter(x, ys, marker=markers.get(env, "o"), s=36, color=[_color(l) for l in labels],
                       edgecolor=shade.get(env, INK), linewidth=0.8, zorder=3, label=env)
            for xi, yi in zip(x, ys):
                if isinstance(yi, float) and np.isfinite(yi):
                    ax.plot([xi, xi], [0, yi], color=GRID, lw=1.5, zorder=1)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels([NICE.get(l, l) for l in labels], rotation=30, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    for ax in axes[n:]:
        ax.axis("off")
    h = [plt.Line2D([], [], marker=markers[e], color="w", markeredgecolor=shade[e],
                    markerfacecolor="#cfcec9", ms=7, label=e) for e in envs]
    axes[0].legend(handles=h, fontsize=8, title="environment", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
# 5. Wave rejection ablation (E2)
# =============================================================================

def plot_wave_ablation(results, names, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, (r, nm) in enumerate(zip(results, names)):
        L = r.log
        t = L["t"]
        ep = np.degrees([(a - b + math.pi) % (2 * math.pi) - math.pi
                         for a, b in zip(L["psi"], L["psi_ref"])])
        m = (t > 75) & (t < 105)
        ax[0].plot(t[m], ep[m], color=SERIES[i], lw=1.0, label=nm)
        x = ep[(t > 10) & np.isfinite(ep)]
        x = x - x.mean()
        dt = float(np.median(np.diff(t)))
        P = np.abs(np.fft.rfft(x)) * 2 / len(x)
        w = 2 * np.pi * np.fft.rfftfreq(len(x), dt)
        k = w < 4
        ax[1].plot(w[k], P[k], color=SERIES[i], lw=1.0, label=nm)
    L = results[0].log
    ax[1].axvspan(np.nanmin(L["omega_true"][L["t"] > 10]), np.nanmax(L["omega_true"][L["t"] > 10]),
                  color=GRID, alpha=0.8, lw=0)
    ax[1].text(np.nanmax(L["omega_true"][L["t"] > 10]) + 0.05, ax[1].get_ylim()[1] * 0.6,
               "omega_e range\nduring the run", color=INK2, ha="left", fontsize=8)
    ax[0].set_title("Heading tracking error psi - psi_ref in shallow water (75-105 s)")
    ax[0].set_xlabel("time [s]")
    ax[0].set_ylabel("[deg]")
    ax[0].legend(fontsize=8)
    ax[1].set_title("Amplitude spectrum of the heading error")
    ax[1].set_xlabel("frequency [rad/s]")
    ax[1].set_ylabel("amplitude [deg]")
    ax[1].legend(fontsize=8)

    for i, (r, nm) in enumerate(zip(results, names)):
        L = r.log
        if i == 0:
            ax[2].plot(L["depth"], L["omega_true"], color=INK2, lw=1, label="true omega_e")
        if "no oscillator" in nm:
            continue
        ax[2].plot(L["depth"], L["omega_hat"], color=SERIES[i], lw=1, ls="--",
                   label=f"model omega: {nm}")
    ax[2].invert_xaxis()
    ax[2].set_xlabel("water depth [m]")
    ax[2].set_ylabel("encounter frequency [rad/s]")
    ax[2].set_title("Frequency used by the internal model")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
# 6. Monte Carlo
# =============================================================================

def plot_monte_carlo(mc_rows, envs, labels, path,
                     metrics=(("heading_err_deg", "|terminal heading error| [deg]"),
                              ("miss_m", "terminal miss distance [m]"),
                              ("ISC", "ISC = integral of |a|^2 dt"))):
    fig, axes = plt.subplots(len(envs), len(metrics), figsize=(5 * len(metrics), 3.2 * len(envs)),
                             squeeze=False)
    for i, env in enumerate(envs):
        for j, (key, title) in enumerate(metrics):
            ax = axes[i, j]
            data = []
            for lab in labels:
                v = [abs(r[key]) for r in mc_rows if r["scenario"] == env and r["label"] == lab
                     and isinstance(r.get(key), float) and np.isfinite(r[key])]
                data.append(v if v else [np.nan])
            bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=True,
                            medianprops=dict(color=INK, lw=1.2),
                            flierprops=dict(marker=".", ms=3, markeredgecolor=INK2))
            for patch, lab in zip(bp["boxes"], labels):
                patch.set_facecolor(_color(lab))
                patch.set_alpha(0.55)
                patch.set_edgecolor(_color(lab))
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels([NICE.get(l, l) for l in labels], rotation=30, ha="right", fontsize=7)
            ax.set_title(f"{env}: {title}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
