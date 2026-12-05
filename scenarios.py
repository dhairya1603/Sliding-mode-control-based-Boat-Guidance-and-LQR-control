"""
scenarios.py
============
The three simulation environments of the study (Proposal Section 9).

E1  Calm water: one leg with a 90 deg change between start course and the
    required arrival heading. Tests the guidance law alone.
E2  Waves over a depth ramp (20 m -> 2 m) with cross-current and wind.
    Tests the depth-dependent encounter frequency and the internal model.
E3  Competition course: three gates, a cardinal mark, the Otter crossing,
    and docking. Tests the whole stack.

Monte Carlo dispersions (apply_dispersion): initial pose, hydrodynamic
coefficients of the true plant (+-20 %), current direction, wave phase.
"""

import math
from dataclasses import dataclass, field, replace
import numpy as np

from environment import Environment, WaveSpec, DepthProfile
from mission import Gate, Waypoint, Target
from obstacles import Obstacle

D2R = math.pi / 180.0


@dataclass
class Scenario:
    key: str
    title: str
    x0: tuple                      # (x, y, psi, u)
    elements: list
    obstacles: list
    current: tuple = (0.0, 0.0)
    wind_force: tuple = (0.0, 0.0)
    wind_moment: float = 0.0
    waves: WaveSpec = None
    depth: DepthProfile = field(default_factory=DepthProfile)
    t_max: float = 200.0

    def make_env(self):
        waves = replace(self.waves) if self.waves is not None else None
        return Environment(self.current, self.wind_force, self.wind_moment,
                           waves, self.depth)


def _gate(center, chi_deg, width=8.0, name="gate", V=1.5):
    """Gate buoys at +-width/2 across the travel direction chi."""
    c = np.array(center, float)
    chi = chi_deg * D2R
    stbd = np.array([math.cos(chi + math.pi / 2), math.sin(chi + math.pi / 2)])
    left = tuple(c - 0.5 * width * stbd)
    right = tuple(c + 0.5 * width * stbd)
    return Gate(left, right, V_transit=V, name=name), [
        Obstacle(left, 0.25, name=name + " port buoy"),
        Obstacle(right, 0.25, name=name + " stbd buoy")]


def scenario_E1():
    return Scenario(
        key="E1", title="E1 calm water: single leg, 90 deg arrival-heading change",
        x0=(0.0, 0.0, 0.0, 1.0),
        elements=[Target((110.0, 30.0), psi_f=90 * D2R, V_f=0.6, r_tol=0.5, name="target")],
        obstacles=[], t_max=220.0)


def scenario_E2():
    waves = WaveSpec(omega0=1.2, beta_w=0.0, A=(2.0, 4.0, 2.0),
                     phases=(0.0, 0.6, 1.2), h_ref=20.0)
    return Scenario(
        key="E2", title="E2 following waves over a 20 m to 2 m depth ramp, cross-current and wind",
        x0=(0.0, 0.0, 0.0, 1.2),
        elements=[Target((160.0, 10.0), psi_f=0.0, V_f=0.8, r_tol=0.5, name="target")],
        obstacles=[],
        current=(0.0, 0.3), wind_force=(0.0, 3.0), wind_moment=0.5,
        waves=waves, depth=DepthProfile(h0=20.0, h1=2.0, x0=0.0, x1=100.0),
        t_max=220.0)


def scenario_E3():
    g1, b1 = _gate((40.0, 0.0), 0.0, name="gate 1")
    g2, b2 = _gate((80.0, 20.0), 45.0, name="gate 2")
    g3, b3 = _gate((150.0, 70.0), 0.0, name="gate 3")
    mark = Obstacle((110.0, 45.0), 0.5, side=0, name="north cardinal", kind="mark")
    # the Otter USV crosses the gate-3 -> dock leg from starboard (heading West),
    # timed to be on a collision course;
    # COLREG rule 15: the boat is give-way and alters to starboard (side = +1)
    otter = Obstacle((165.0, 85.0), 0.6, vel=(0.0, -0.8), t_go=125.0,
                     side=+1, margin=2.0, name="Otter", kind="otter")
    waves = WaveSpec(omega0=2.0, beta_w=180 * D2R, A=(1.5, 3.0, 1.5), h_ref=10.0)
    elements = [
        g1, g2,
        Waypoint((118.0, 45.0), V_end=1.5, r_tol=2.0, name="mark (pass north)"),
        g3,
        Target((185.0, 100.0), psi_f=90 * D2R, V_f=0.6, r_tol=0.5, dock=True, name="dock"),
    ]
    return Scenario(
        key="E3", title="E3 course: 3 gates, cardinal mark, Otter crossing, docking",
        x0=(0.0, 0.0, 0.0, 1.0),
        elements=elements, obstacles=b1 + b2 + b3 + [mark, otter],
        current=(0.1, 0.15), wind_force=(-2.0, 1.0), waves=waves,
        depth=DepthProfile(h0=10.0, h1=4.0, x0=0.0, x1=200.0), t_max=400.0)


SCENARIOS = {"E1": scenario_E1, "E2": scenario_E2, "E3": scenario_E3}


def get_scenario(key):
    return SCENARIOS[key]()


def apply_dispersion(scn, rng):
    """Monte Carlo dispersion of initial pose, current direction, wave phase."""
    x, y, psi, u = scn.x0
    scn.x0 = (x + rng.uniform(-2, 2), y + rng.uniform(-2, 2),
              psi + rng.uniform(-60, 60) * D2R, u * rng.uniform(0.8, 1.2))
    cmag = float(np.hypot(*scn.current))
    if cmag > 0:
        ang = rng.uniform(-math.pi, math.pi)
        scn.current = (cmag * math.cos(ang), cmag * math.sin(ang))
    if scn.waves is not None:
        scn.waves = replace(scn.waves, phases=tuple(rng.uniform(0, 2 * math.pi, 3)))
    return scn
