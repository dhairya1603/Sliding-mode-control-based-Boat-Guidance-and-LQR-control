"""
controller.py
=============
Inner loop: internal-model augmented LQR (Proposal Section 6).

Linear model about straight cruising (u = U0, v = r = 0, T0 = X_u U0),
error states x = [du, v~, r~, psi~], inputs [dT, delta~]:

        | -X_u/m_u        0                       0             0 |
    A = |  0         -Y_v/m_v       -(m_u U0 + Y_r)/m_v         0 |
        |  0   ((m_u-m_v)U0 - N_v)/m_r       -N_r/m_r            0 |
        |  0              0                       1             0 |

    B = [[1/m_u, 0], [0, T0/m_v], [0, -L T0/m_r], [0, 0]]

Internal model per channel j in {u, psi}, driven by the tracking error e_j:
    xi_dot = e_j,   z1_dot = z2,   z2_dot = -omega_e^2 z1 + e_j
(integrator: current / wind; oscillator: waves at the encounter frequency)

Augmented 10-state system  A_aug = [[A, 0], [B_c C, A_c]],  B_aug = [B; 0].
Gain from the discrete Riccati equation on the ZOH-discretised system,
scheduled on U0 and omega_e.
"""

import math
import numpy as np
from scipy.linalg import expm, solve_discrete_are

from params import wrap


# =============================================================================
# Linear model and steady-turn gains  (Section 6.1)
# =============================================================================

def linear_model(p, U0, munk=True):
    U0 = max(U0, 1e-3)
    T0 = p.X_u * U0
    mu, mv, mr = p.m_u, p.m_v, p.m_r
    a23 = -(mu * U0 + p.Y_r) / mv
    a32 = (((mu - mv) * U0) if munk else 0.0) - p.N_v
    a32 /= mr
    A = np.array([[-p.X_u / mu, 0.0, 0.0, 0.0],
                  [0.0, -p.Y_v / mv, a23, 0.0],
                  [0.0, a32, -p.N_r / mr, 0.0],
                  [0.0, 0.0, 1.0, 0.0]])
    B = np.array([[1.0 / mu, 0.0],
                  [0.0, T0 / mv],
                  [0.0, -p.L * T0 / mr],
                  [0.0, 0.0]])
    return A, B


def steady_turn_gains(p, U0, munk=True):
    """G_r = r/delta and G_v = v/delta in a steady turn at speed U0.
    Returns (G_r, G_v, D) with D > 0 meaning straight-line stable."""
    A, B = linear_model(p, U0, munk)
    a22, a23, a32, a33 = A[1, 1], A[1, 2], A[2, 1], A[2, 2]
    b2, b3 = B[1, 1], B[2, 1]
    D = a22 * a33 - a23 * a32
    Gr = (a32 * b2 - a22 * b3) / D
    Gv = (a23 * b3 - a33 * b2) / D
    return Gr, Gv, D


def r_max(p, V, munk=True):
    """Maximum steady yaw rate at speed V: |G_r(V)| * delta_max, capped at r_cap
    (the linear model over-predicts turn rate at high speed)."""
    Gr, _, _ = steady_turn_gains(p, max(V, 0.05), munk)
    return min(abs(Gr) * p.delta_max, p.r_cap)


# =============================================================================
# Internal model and augmentation  (Section 6.2)
# =============================================================================

IDX_PLANT = [0, 1, 2, 3]
IDX_XI_U, IDX_Z_U = 4, [5, 6]
IDX_XI_PSI, IDX_Z_PSI = 7, [8, 9]
C_U = np.array([1.0, 0.0, 0.0, 0.0])
C_PSI = np.array([0.0, 0.0, 0.0, 1.0])


def internal_model(omega):
    """A_im, B_im for states [xi, z1, z2]."""
    A = np.array([[0.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0],
                  [0.0, -omega ** 2, 0.0]])
    B = np.array([1.0, 0.0, 1.0])
    return A, B


def augmented_model(A, B, omega, use_int=True, use_osc=True):
    """Full 10-state augmented model, plus the list of active state indices."""
    Aa = np.zeros((10, 10))
    Ba = np.zeros((10, 2))
    Aa[:4, :4] = A
    Ba[:4, :] = B
    Aim, Bim = internal_model(omega)
    for base, C in ((4, C_U), (7, C_PSI)):
        Aa[base:base + 3, base:base + 3] = Aim
        Aa[base:base + 3, :4] = np.outer(Bim, C)
    active = list(IDX_PLANT)
    if use_int:
        active += [IDX_XI_U]
    if use_osc:
        active += IDX_Z_U
    if use_int:
        active += [IDX_XI_PSI]
    if use_osc:
        active += IDX_Z_PSI
    active = sorted(active)
    return Aa, Ba, active


def zoh(A, B, dt):
    n, m = A.shape[0], B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A * dt
    M[:n, n:] = B * dt
    E = expm(M)
    return E[:n, :n], E[:n, n:]


def weights(cp):
    q = np.array([1 / cp.du_bar ** 2, 1 / cp.v_bar ** 2, 1 / cp.r_bar ** 2,
                  1 / cp.psi_bar ** 2,
                  1 / cp.xi_u_bar ** 2, 1 / cp.z_u_bar ** 2, 1 / cp.z_u_bar ** 2,
                  1 / cp.xi_psi_bar ** 2, 1 / cp.z_psi_bar ** 2, 1 / cp.z_psi_bar ** 2])
    R = np.diag([1 / cp.dT_bar ** 2, 1 / cp.delta_bar ** 2])
    return q, R


def lqr_gain(p, cp, U0, omega, use_int=True, use_osc=True, munk=True, dt=None):
    """Discrete LQR gain (2 x 10; zeros in the columns of unused states)."""
    dt = cp.h_C if dt is None else dt
    A, B = linear_model(p, U0, munk)
    Aa, Ba, act = augmented_model(A, B, omega, use_int, use_osc)
    Aa, Ba = Aa[np.ix_(act, act)], Ba[act, :]
    q, R = weights(cp)
    Q = np.diag(q[act])
    Ad, Bd = zoh(Aa, Ba, dt)
    P = solve_discrete_are(Ad, Bd, Q, R)
    Ka = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    K = np.zeros((2, 10))
    K[:, act] = Ka
    return K


def controllability_rank(p, U0, omega, use_int=True, use_osc=True, munk=True):
    A, B = linear_model(p, U0, munk)
    Aa, Ba, act = augmented_model(A, B, omega, use_int, use_osc)
    Aa, Ba = Aa[np.ix_(act, act)], Ba[act, :]
    n = Aa.shape[0]
    Cm = np.hstack([np.linalg.matrix_power(Aa, i) @ Ba for i in range(n)])
    return np.linalg.matrix_rank(Cm, tol=1e-9), n


def heading_bandwidth(p, cp, U0, munk=True):
    """-3 dB bandwidth of psi_ref -> psi for the integrator-only design.
    Used to check the timescale-separation assumption of the guidance."""
    A, B = linear_model(p, U0, munk)
    K = lqr_gain(p, cp, U0, 1.0, use_int=True, use_osc=False, munk=munk)
    Aa, Ba, act = augmented_model(A, B, 1.0, True, False)
    Aa, Ba, K = Aa[np.ix_(act, act)], Ba[act, :], K[:, act]
    n = len(act)
    e4 = np.zeros(n); e4[3] = 1.0
    Kp = K[:, :4]
    # reference enters through psi_tilde = psi - psi_ref
    G = np.zeros(n)
    G[:4] = B @ Kp[:, 3]
    # integrator row of the heading channel: xi_psi_dot = psi - psi_ref
    G[act.index(IDX_XI_PSI)] -= 1.0
    Acl = Aa - Ba @ K
    best = None
    for w in np.logspace(-2, 1.5, 400):
        H = e4 @ np.linalg.solve(1j * w * np.eye(n) - Acl, G)
        if abs(H) < 1 / math.sqrt(2):
            best = w
            break
    return best if best is not None else 30.0


# =============================================================================
# The controller
# =============================================================================

class IMPLQR:
    """Gain-scheduled internal-model LQR with feedforward and anti-windup."""

    def __init__(self, design, cp):
        self.p = design
        self.cp = cp
        self._K = {}
        self._im = {}
        self.xi = [0.0, 0.0]              # [xi_u, xi_psi]
        self.z = [[0.0, 0.0], [0.0, 0.0]]  # [[z1u, z2u], [z1psi, z2psi]]
        self.last = {}

    # -------------------------------------------------------- gain schedule
    def gain(self, U0, omega):
        cp = self.cp
        use_osc = cp.use_oscillator and omega >= cp.omega_min
        iU = int(round(max(U0, 0.3) / cp.U_res))
        iw = int(round(omega / cp.w_res)) if use_osc else -1
        key = (iU, iw)
        K = self._K.get(key)
        if K is None:
            K = lqr_gain(self.p, cp, iU * cp.U_res, max(iw, 1) * cp.w_res,
                         cp.use_integrator, use_osc, cp.design_munk)
            self._K[key] = K
        return K, use_osc

    def _im_discrete(self, omega):
        """Exact discretisation of the 2-state oscillator driven by e."""
        iw = int(round(omega / self.cp.w_res))
        D = self._im.get(iw)
        if D is None:
            w = iw * self.cp.w_res
            A = np.array([[0.0, 1.0], [-w * w, 0.0]])
            B = np.array([[0.0], [1.0]])
            Ad, Bd = zoh(A, B, self.cp.h_C)
            D = (Ad, Bd[:, 0])
            self._im[iw] = D
        return D

    # ------------------------------------------------------------------ step
    def step(self, est, ref, ff, omega_hat):
        """
        est : Estimate (u, v, r, psi)
        ref : dict u_ref, v_ref, r_ref, psi_ref
        ff  : dict T_ff, delta_ff
        Returns T_cmd, delta_cmd and an info dict.
        """
        p, cp = self.p, self.cp
        e = np.array([est.u - ref["u_ref"],
                      est.v - ref["v_ref"],
                      est.r - ref["r_ref"],
                      wrap(est.psi - ref["psi_ref"])])
        K, use_osc = self.gain(ref["u_ref"], omega_hat)
        if not use_osc:
            self.z = [[0.0, 0.0], [0.0, 0.0]]
        xa = np.concatenate([e, [self.xi[0]], self.z[0], [self.xi[1]], self.z[1]])
        u_fb = -K @ xa
        T_raw = ff["T_ff"] + u_fb[0]
        d_raw = ff["delta_ff"] + u_fb[1]
        T_cmd = min(max(T_raw, max(p.T_min, cp.T_floor)), p.T_max)
        d_cmd = min(max(d_raw, -p.delta_max), p.delta_max)
        sat_T = T_cmd != T_raw
        sat_d = d_cmd != d_raw

        # internal-model update with conditional integration (anti-windup)
        h = cp.h_C
        errs = (e[0], e[3])
        frozen = (sat_T, sat_d)
        for j in range(2):
            if frozen[j]:
                continue
            if cp.use_integrator:
                self.xi[j] += h * errs[j]
            if use_osc:
                Ad, Bd = self._im_discrete(omega_hat)
                z = Ad @ np.array(self.z[j]) + Bd * errs[j]
                self.z[j] = [float(z[0]), float(z[1])]

        self.last = dict(e=e, u_fb=u_fb, sat_T=sat_T, sat_d=sat_d, use_osc=use_osc)
        return T_cmd, d_cmd, self.last
