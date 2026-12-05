# Boat GNC simulation study: SMC-RO guidance + internal-model LQR

<img width="519" height="615" alt="boat_rend_4" src="https://github.com/user-attachments/assets/2e9da8a3-7f90-45ab-928f-d5395a92476b" />

#Orthographic view of the boat

<img width="988" height="770" alt="boat_rend_3" src="https://github.com/user-attachments/assets/fb8601a4-adf1-4e6c-a19c-accaff0aaf70" />

#2 actuators in the boat

<img width="1196" height="770" alt="boat_rend_2" src="https://github.com/user-attachments/assets/4ec53a22-d53c-47c3-95b8-836ec48f7950" />

#Lidar sensor in the boat

<img width="971" height="770" alt="boat_rend_1" src="https://github.com/user-attachments/assets/5d3cc28a-c365-4816-b9b4-8190700767fd" />

#Boat with lid open and float ring

Simulation of the full guidance, navigation and control loop for the 2.1 m x 0.8 m
single-hull boat with one vectored thruster. 

The full report is available as `boat_gnc_report.pdf`
The full CAD model is available as [CAD file link]([https://google.com](https://a360.co/4ArHvtc))
```
python main.py              # full study (about 6 min on 2 cores): nominal + ablations + 10 Monte Carlo runs
python main.py --quick      # nominal study + ablations (about 1 min)
python main.py --mc 30      # more Monte Carlo runs
python main.py --scenarios E1 E3 --phis linear constant --workers 4
```
Requires numpy, scipy and matplotlib. Outputs go to `results/`.

## One file per component

| File | Block in the GNC diagram | Page Number |
| --- | --- | --- |
| `params.py` | all parameters (boat, guidance, control, navigation, simulation) | – |
| `environment.py` | flight dynamics and environment: current, wind, depth profile, waves, dispersion relation, encounter frequency | 2 |
| `boat_dynamics.py` | plant: nonlinear 3-DOF model with added-mass Coriolis and Munk terms, thrust lag, servo rate limit, RK4 | 2 |
| `navigation.py` | sensors + state estimator: RTK-GNSS, compass, gyro, speed log, echo sounder; 8-state EKF with current; omega_e estimate from depth; slow-disturbance estimate d_hat | 2, 6.4 |
| `mission.py` | mission manager: gates, marks, targets, dock; aim points; stage switching | 4.1 |
| `guidance.py` | SMC-RO guidance: signed heading error, sliding law, 7 functions eps(R), feasibility cap, R_th, speed envelope, closed-form a_t and a_n; LOS baseline | 3 |
| `obstacles.py` | vortex bias (COLREG side) and higher-order CBF safety QP | 4.2 |
| `interface.py` | guidance-to-control translation: V_ref, chi_ref, current removal, steady-turn sideslip, feedforward | 5 |
| `controller.py` | linear model, steady-turn gains, 10-state internal-model augmentation, discrete LQR, gain scheduling on (U, omega_e), anti-windup | 6 |
| `simulator.py` | closed loop: plant 100 Hz, navigation and control 50 Hz, guidance 10 Hz | 8 |
| `scenarios.py` | E1 calm, E2 waves over a 20 m to 2 m depth ramp, E3 full course; Monte Carlo dispersions | 9 |
| `metrics.py` | arrival errors, ISC, energy, clearance, tracking, success | 9 |
| `plotting.py` | figures | – |
| `main.py` | the study | 9 |

## What is the Novelty over the current state-of-the-art NGC stack ?

These were needed for the loop to work in simulation. Each one is a parameter, so it can be switched off.

1. **Approach-angle shaping (`k_f`).** The aim point alone left 14–21° arrival-heading errors. The fix
   rotates the line of sight, lambda_d = lambda + k_f (lambda − chi_f). This drives the line-of-sight
   angle itself to chi_f. It sits inside the same sliding law as the vortex bias. Ablation: E1 with
   `k_f = 0`.
2. **Course hold inside `R_hold = 2.5 m`.** The (V/R) sin e term blows up as R goes to 0. Inside this
   range the boat holds its course.
3. **R_th is evaluated at the current speed**, not at V_f. At V_f the cap is already zero far out.
4. **Steering thrust floor `T_floor = X_u V_steer`.** A vectored thruster cannot steer at zero thrust.
   Without the floor, the boat lost heading while braking.
5. **The CBF acts only within one turning radius.** Inside the COLREG look-ahead zone the vortex bias
   leads the manoeuvre. A minimum-deviation CBF on its own turned toward the Otter's path.
6. **Envelope horizon `tau_V = 0.6 s`** instead of one guidance step, to stay within the inner-loop
   bandwidth.

The hull coefficients, wave loads and sensor noise are representative values, not identified ones.
Replace them in `params.py` and `scenarios.py` with values from your system-identification trials
(Section 11.2 of the long proposal).
