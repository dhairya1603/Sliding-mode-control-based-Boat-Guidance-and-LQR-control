"""
params.py
=========
All parameters of the boat GNC simulation study, grouped by component.

Units: SI throughout, angles in radians (degrees only where a name says so).
Frame: North-East-Down, so x = North, y = East, heading psi measured from
North towards East. A positive cross product a x b = a_x b_y - a_y b_x means
b lies to starboard of a.
"""

from dataclasses import dataclass, field, replace
import math
import numpy as np


# =============================================================================
# Boat (plant) parameters  -- Section 2 of the proposal
# =============================================================================

@dataclass
class BoatParams:
    # Rigid body
    m: float = 55.0            # mass [kg]
    Iz: float = 25.0           # yaw inertia [kg m^2]
    length: float = 2.10       # hull length [m]
    beam: float = 0.80         # hull beam [m]
    L: float = 0.90            # thruster pivot distance aft of CG [m]

    # Added mass (positive convention)
    X_udot: float = 5.0
    Y_vdot: float = 25.0
    N_rdot: float = 10.0

    # Linear damping
    X_u: float = 20.0          # [N s/m]
    Y_v: float = 500.0
    Y_r: float = 10.0
    N_v: float = 5.0
    N_r: float = 45.0

    # Actuator: one vectored thruster
    T_min: float = 0.0                       # no reverse thrust [N]
    T_max: float = 60.0                      # [N]
    delta_max: float = math.radians(30.0)    # thrust-vector angle limit
    delta_rate_max: float = math.radians(90.0)  # servo slew limit [rad/s]
    tau_T: float = 0.15                      # thrust lag [s]
    tau_delta: float = 0.08                  # servo time constant [s]
    r_cap: float = 0.7                       # yaw-rate ceiling from nonlinear cross-flow drag [rad/s]

    # Electrical power model  P = T u / eta0 + c_i T^1.5
    eta0: float = 0.5
    c_i: float = 0.0

    @property
    def m_u(self):
        return self.m + self.X_udot

    @property
    def m_v(self):
        return self.m + self.Y_vdot

    @property
    def m_r(self):
        return self.Iz + self.N_rdot

    @property
    def l_b(self):
        """Circumscribed radius of the hull (used for clearance)."""
        return math.hypot(0.5 * self.length, 0.5 * self.beam)

    def dispersed(self, rng, frac=0.2):
        """Copy with hydrodynamic coefficients scaled by U(1-frac, 1+frac).
        Used for the *true* plant in Monte Carlo runs; the controller keeps
        the nominal (design) values."""
        names = ["X_udot", "Y_vdot", "N_rdot", "X_u", "Y_v", "Y_r", "N_v", "N_r"]
        kw = {n: getattr(self, n) * rng.uniform(1 - frac, 1 + frac) for n in names}
        return replace(self, **kw)


# =============================================================================
# Guidance parameters  -- Sections 3 and 4 of the proposal
# =============================================================================

@dataclass
class GuidanceParams:
    h_G: float = 0.10                  # guidance period [s]

    # Sliding law  e_dot = -k_e e - eps(R) sat(e/phi)
    k_e: float = 0.25                  # [1/s]  (the only term left inside R_th)
    eps0: float = 0.15                 # [rad/s]
    phi: float = math.radians(35.0)    # boundary layer [rad]
    Gamma_max: float = 3.0             # cap of the terminal-rigid family
    Rth_factor: float = 1.5            # R_th = Rth_factor * R*
    rmax_margin: float = 0.80          # use 80 % of turn capability in guidance
    V_min: float = 0.25                # floor on V inside 1/V terms [m/s]

    # Speed envelope  V_M = V_f + (V0 - V_f) log10(1 + b rho + c rho^2)
    kappa: float = 0.8
    dV: float = 0.10                   # terminal tolerance [m/s]
    V_steer: float = 0.45              # minimum steering speed [m/s]
    V_cruise: float = 1.5              # transit speed [m/s]
    tau_V: float = 0.6                 # horizon to enforce the envelope [s]
    thrust_margin: float = 0.9         # leave 10 % thrust for feedback

    # Energy weight in J = a_t^2 + a_n^2 + w_P P
    w_P: float = 1.0e-3

    # Terminal heading (aim point + approach-angle shaping)
    d_A: float = 25.0                  # aim-point distance [m]
    R_sw: float = 0.75                 # switch radius at the aim point [m]
    R_hold: float = 2.5                # hold course inside this range (LOS term blows up as R -> 0) [m]
    k_f: float = 1.0                   # LOS shaping lambda_d = lambda + k_f (lambda - chi_f); 0 = aim point only
    shape_max: float = math.radians(60.0)
    b_nom: float = 4.0                 # preferred envelope shape (capped by the drag rule)

    # Obstacles: vortex bias + HOCBF
    D_keep: float = 0.6                # keep-out margin beyond hull+buoy [m]
    D_cbf: float = 0.2                 # hard CBF margin beyond hull+buoy [m]
    dlam_max: float = math.radians(60.0)
    gamma1: float = 0.4
    gamma2: float = 0.8
    T_look: float = 10.0               # look-ahead for moving obstacles [s]
    w_n: float = 100.0
    w_s: float = 1.0e4

    # Slow-disturbance feedforward in guidance
    use_dhat: bool = True

    # LOS baseline (only used when guidance = "los")
    k_los: float = 0.5
    R_slow: float = 25.0


# =============================================================================
# Control parameters  -- Section 6 of the proposal
# =============================================================================

@dataclass
class ControlParams:
    h_C: float = 0.02                  # control period [s]

    # Bryson scaling for Q: largest acceptable value of each state
    du_bar: float = 0.15               # [m/s]
    v_bar: float = 0.30                # [m/s]
    r_bar: float = math.radians(15.0)  # [rad/s]
    psi_bar: float = math.radians(8.0) # [rad]
    xi_u_bar: float = 0.6              # integrated speed error [m]
    xi_psi_bar: float = 0.15           # integrated heading error [rad s]
    z_u_bar: float = 0.3               # oscillator states (speed channel)
    z_psi_bar: float = 0.05            # oscillator states (heading channel)

    # R: largest acceptable input deviation
    dT_bar: float = 18.0               # [N]
    delta_bar: float = math.radians(30.0)

    # Internal model options
    use_integrator: bool = True
    use_oscillator: bool = True
    omega_min: float = 0.2             # drop oscillator below this [rad/s]

    # Thrust floor: a vectored thruster only steers while it pushes
    T_floor: float = 9.0               # = X_u * V_steer: enough thrust to steer [N]

    # Feedforward / interface options
    use_sideslip_ff: bool = True
    tau_r_ref: float = 0.3             # smoothing of the 10 Hz turn-rate command [s]
    design_munk: bool = True           # include Munk moment in design model

    # Gain scheduling resolution
    U_res: float = 0.1
    w_res: float = 0.05


# =============================================================================
# Navigation parameters
# =============================================================================

@dataclass
class NavParams:
    # Sensor noise (1 sigma) and rates
    sig_pos: float = 0.03              # RTK-GNSS position [m]
    sig_vel: float = 0.03              # GNSS ground velocity [m/s]
    sig_psi: float = math.radians(0.5) # compass [rad]
    sig_r: float = math.radians(0.1)   # gyro [rad/s]
    sig_u: float = 0.04                # speed log [m/s]
    sig_h: float = 0.05                # echo sounder [m]
    rate_gnss: float = 10.0            # [Hz]
    rate_log: float = 5.0
    rate_depth: float = 2.0

    # EKF process noise (continuous-time spectral densities)
    q_pos: float = 1e-4
    q_psi: float = 1e-5
    q_u: float = 0.02
    q_v: float = 0.05
    q_r: float = 0.05
    q_c: float = 1e-5                  # current random walk

    # Filters
    tau_omega: float = 5.0             # omega_e filter [s]
    tau_dhat: float = 3.0              # slow disturbance filter [s]
    dhat_max: float = 0.3              # clip [m/s^2]

    # How the controller's internal-model frequency is obtained:
    #  "adaptive": omega_e(h, U, mu) with k from the measured depth (proposed)
    #  "deep":     omega_e with deep-water k = w0^2/g (ignores depth)
    #  "fixed":    the absolute wave frequency w0 (ignores depth and speed)
    omega_mode: str = "adaptive"


# =============================================================================
# Simulation parameters
# =============================================================================

@dataclass
class SimParams:
    dt: float = 0.01                   # plant integration step [s]
    coast_time_max: float = 20.0       # max coasting time after docking [s]
    record_every: int = 2              # log every n plant steps (=control rate)


@dataclass
class AllParams:
    boat: BoatParams = field(default_factory=BoatParams)
    guid: GuidanceParams = field(default_factory=GuidanceParams)
    ctrl: ControlParams = field(default_factory=ControlParams)
    nav: NavParams = field(default_factory=NavParams)
    sim: SimParams = field(default_factory=SimParams)

    def copy(self, **changes):
        """Return a copy; changes may be given as e.g. ctrl=dict(use_oscillator=False)."""
        out = AllParams(boat=replace(self.boat), guid=replace(self.guid),
                        ctrl=replace(self.ctrl), nav=replace(self.nav),
                        sim=replace(self.sim))
        for group, kw in changes.items():
            setattr(out, group, replace(getattr(out, group), **kw))
        return out


def wrap(a):
    """Wrap an angle to (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def cross2(a, b):
    """Planar cross product a x b (positive: b is to starboard of a)."""
    return a[0] * b[1] - a[1] * b[0]


def unit(angle):
    return np.array([math.cos(angle), math.sin(angle)])
