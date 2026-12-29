#
# Copyright (c) The acados authors.
#
# This file is part of acados.
#
# Licensed under the 2-Clause BSD License.

"""
Fuel-efficient speed and gear-shift co-optimization with AcadosMixedIntegerOcpSolver

Longitudinal vehicle model and mixed-integer nonlinear MPC (HybridTrackingMpc with optimize_fuel=True,
non-convexified fuel and dynamics) of

    S. Mallick, G. Battocletti, Q. Dong, A. Dabiri, B. De Schutter,
    Learning-Based MPC for Fuel Efficient Control of Autonomous Vehicles with Discrete Gear Selection,
    IEEE Control Systems Letters, 2025. https://ieeexplore.ieee.org/document/11018614
    (code: https://github.com/SamuelMallick/mpcrl-vehicle-gears, branch paper-2025)

The vehicle and engine models follow Y. Shao et al., Vehicle Speed and Gear Position Co-Optimization for
Energy-Efficient Connected and Autonomous Vehicles, 2020.

    min   sum_{k=0}^{N} gamma * ||x_k - x_ref,k||_Q^2 + sum_{k=0}^{N-1} dt * (p0 + p1 w_e,k + p2 w_e,k T_e,k)
    s.t.  x_0 = measured state,   x_{k+1} = F_RK4(x_k, u_k)   (dt = 1 s)
          w_e,k = v_k n(g_k) 60 / (2 pi)                   in [w_e_idle, w_e_max]   (engine speed)
          v_{k+1} n(g_k) 60 / (2 pi)                       in [w_e_idle, w_e_max]   (k <= N-2)
          |v_{k+1} - v_k| <= a_max dt,   |T_e,k - T_e,k-1| <= dT_e_max dt
          sum_i g_{k,i} = 1,   g_k <= A g_{k-1}   (one-hot gear, shift by at most one gear)
          g_{k,i} in {0, 1}

with n(g) = z_f / r_r * sum_i z_t,i g_i the total transmission ratio of the selected gear.

States   x = [d, v, T_e_prev, g_prev_1..6]  (position, velocity, previous torque and gear)
Controls u = [T_e, F_b, g_1..6]             (engine torque, brake force, one-hot gear, g is binary)
Params   p = [d_ref, v_ref]                 (reference of each stage)

The previous torque and gear are part of the state, such that the torque-rate and gear-shift constraints are
linear constraints C x + D u, also at the first stage, where they couple to the applied input of the last
time step. These states are copies of the inputs, x_{k+1} = u_k, while position and velocity are integrated
with RK4, in the model and in the plant (the original code uses one explicit Euler step in both).

The closed loop reproduces the evaluation episodes of the paper (trajectory type 2, flat road): the reference
and the initial state of each episode are generated with the same random numbers as in the original code.
"""

from dataclasses import dataclass
from time import perf_counter

import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from acados_template import (AcadosOcp, AcadosModel, AcadosMixedIntegerOcpSolver, AcadosSim, AcadosSimSolver,
                             ACADOS_INFTY, latexify_plot)

latexify_plot()

# ------------------------------------------------------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------------------------------------------------------
N = 15                      # prediction horizon (intervals)
EPISODE_LENGTH = 100        # closed-loop steps per episode
EPISODES = list(range(100))            # evaluation episodes (0..99 in the paper) to simulate
PLOT_EPISODES = [3]
EVALUATION_SEED = 10        # seed of the evaluation episodes in the paper
N_HORIZON_BINARY = 5        # binary constraints are enforced at stages 0..N_HORIZON_BINARY-1 (rest relaxed)

# Soft constraints: violations are penalized with SLACK_PENALTY_L1 * s + 0.5 * SLACK_PENALTY_L2 * s^2 per slack s
SOFT_NONLINEAR_CONSTRAINTS = False  # engine speed and acceleration limits, stages 0..N-1
SLACK_PENALTY_L1 = 1e2
SLACK_PENALTY_L2 = 1e1

# fuel-rate coefficients [g/s]: p0 + p1 w_e + p2 w_e T_e, w_e in rpm and T_e in Nm
FUEL_COEFFICIENTS = (0.04918, 0.001897, 4.5232e-5)

# layout of the states x = [d, v, T_e_prev, g_prev] and controls u = [T_e, F_b, g], see create_model
X_VEHICLE = slice(0, 2)
X_T_E_PREV = 2
X_GEAR_PREV = slice(3, None)
U_T_E = 0
U_GEAR = slice(2, None)


@dataclass(frozen=True)
class VehicleConfig:
    m: float = 1500.0           # mass [kg]
    C_wind: float = 0.4071      # air drag coefficient [kg/m]
    mu: float = 0.015           # rolling resistance coefficient
    g: float = 9.81             # gravitational acceleration [m/s^2]
    r_r: float = 0.3554         # wheel radius [m]
    z_f: float = 3.39           # final drive ratio
    z_t: tuple = (4.484, 2.872, 1.842, 1.414, 1.000, 0.742)  # gear ratios
    w_e_max: float = 3000.0     # maximum engine speed [rpm]
    w_e_idle: float = 900.0     # idle engine speed [rpm]
    T_e_max: float = 300.0      # maximum engine torque [Nm]
    T_e_idle: float = 15.0      # idle engine torque [Nm]
    dT_e_max: float = 100.0     # maximum engine torque rate [Nm/s]
    F_b_max: float = 9000.0     # maximum brake force [N]
    a_max: float = 3.0          # maximum acceleration and deceleration [m/s^2]
    alpha: float = 0.0          # road gradient [rad]
    dt: float = 1.0             # sampling time [s]
    N_int: int = 1              # RK4 steps per interval
    tracking_weight: float = 0.01                 # gamma
    Q: tuple = (1.0, 0.1)                         # tracking weights of position and velocity

    @property
    def n_gears(self):
        return len(self.z_t)

    def ratio(self, i):
        """Total transmission ratio n_i = z_f z_t,i / r_r [1/m] of gear i."""
        return self.z_f * self.z_t[i] / self.r_r

    @property
    def v_min(self):
        """Lowest velocity at which the engine runs at idle speed in the first gear."""
        return self.w_e_idle * 2 * np.pi / (60 * self.ratio(0))

    @property
    def v_max(self):
        """Highest velocity at which the engine runs at maximum speed in the last gear."""
        return self.w_e_max * 2 * np.pi / (60 * self.ratio(self.n_gears - 1))

    def shift_matrix(self):
        """A[i, j] = 1 if gear i can be engaged after gear j (same or adjacent gear)."""
        n = self.n_gears
        return np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)


# ------------------------------------------------------------------------------------------------------------------
# Model
# ------------------------------------------------------------------------------------------------------------------
def acceleration(c: VehicleConfig, v, T_e, F_b, n):
    """Longitudinal acceleration for engine torque T_e, brake force F_b and transmission ratio n."""
    return (T_e * n - c.C_wind * v**2 - F_b) / c.m - c.g * c.mu * np.cos(c.alpha) - c.g * np.sin(c.alpha)


def vehicle_ode(c: VehicleConfig, x, u):
    """Continuous-time dynamics of x = [d, v] with u = [T_e, F_b, n] (n: transmission ratio of the gear)."""
    return ca.vertcat(x[1], acceleration(c, x[1], u[0], u[1], u[2]))


def rk4_map(c: VehicleConfig) -> ca.Function:
    """RK4 integrator of the vehicle over one interval: (x, u) -> x+ with x = [d, v], u = [T_e, F_b, n]."""
    x, u = ca.SX.sym("x", 2), ca.SX.sym("u", 3)
    ode = ca.Function("vehicle_ode", [x, u], [vehicle_ode(c, x, u)])
    rk4 = ca.simpleRK(ode, c.N_int, 4)
    return ca.Function("vehicle_rk4", [x, u], [rk4(x, u, c.dt)])


def engine_speed(v, n):
    """Engine speed in rpm."""
    return v * n * 60 / (2 * np.pi)


def fuel_rate(T_e, w_e):
    p0, p1, p2 = FUEL_COEFFICIENTS
    return p0 + p1 * w_e + p2 * w_e * T_e


def create_model(c: VehicleConfig) -> AcadosModel:
    ng = c.n_gears
    d, v, T_prev = ca.SX.sym("d"), ca.SX.sym("v"), ca.SX.sym("T_e_prev")
    g_prev = ca.SX.sym("g_prev", ng)
    T_e, F_b = ca.SX.sym("T_e"), ca.SX.sym("F_b")
    gear = ca.SX.sym("gear", ng)
    p = ca.SX.sym("p", 2)                       # [d_ref, v_ref]

    n = sum(c.ratio(i) * gear[i] for i in range(ng))
    x_next = rk4_map(c)(ca.vertcat(d, v), ca.vertcat(T_e, F_b, n))
    v_next = x_next[1]
    w_e = engine_speed(v, n)
    w_e_next = engine_speed(v_next, n)          # engine speed at the end of the interval, still in gear g_k

    model = AcadosModel()
    model.name = "vehicle_gears"
    model.x = ca.vertcat(d, v, T_prev, g_prev)
    model.u = ca.vertcat(T_e, F_b, gear)
    model.p = p
    model.disc_dyn_expr = ca.vertcat(x_next, T_e, gear)

    error = ca.vertcat(d, v) - p
    tracking = c.tracking_weight * ca.dot(error, ca.DM(c.Q) * error)
    model.cost_expr_ext_cost = tracking + c.dt * fuel_rate(T_e, w_e)
    model.cost_expr_ext_cost_0 = model.cost_expr_ext_cost
    model.cost_expr_ext_cost_e = tracking

    model.con_h_expr = ca.vertcat(w_e, w_e_next, v_next - v)
    model.con_h_expr_0 = model.con_h_expr

    model.x_labels = ["d", "v", "T_e_prev"] + [f"g_prev_{i}" for i in range(ng)]
    model.u_labels = ["T_e", "F_b"] + [f"g_{i}" for i in range(ng)]
    return model


# ------------------------------------------------------------------------------------------------------------------
# OCP and solver
# ------------------------------------------------------------------------------------------------------------------
def create_solver(c: VehicleConfig) -> AcadosMixedIntegerOcpSolver:
    ng = c.n_gears
    ocp = AcadosOcp()
    ocp.model = create_model(c)
    nx, nu = ocp.model.x.rows(), ocp.model.u.rows()
    ocp.parameter_values = np.zeros(2)

    ocp.cost.cost_type = ocp.cost.cost_type_0 = ocp.cost.cost_type_e = "EXTERNAL"

    # box constraints on controls: T_e in [T_e_idle, T_e_max], F_b in [0, F_b_max], gear in [0, 1] and binary
    ocp.constraints.idxbu = np.arange(nu)
    ocp.constraints.lbu = np.r_[c.T_e_idle, 0.0, np.zeros(ng)]
    ocp.constraints.ubu = np.r_[c.T_e_max, c.F_b_max, np.ones(ng)]
    ocp.constraints.idxbinu = np.arange(nu)[U_GEAR]
    ocp.constraints.x0 = np.zeros(nx)

    # linear path constraints: sum(g) = 1, |T_e - T_e_prev| <= dT_e_max dt, g - A g_prev <= 0
    C, D = np.zeros((2 + ng, nx)), np.zeros((2 + ng, nu))
    lg, ug = np.zeros(2 + ng), np.zeros(2 + ng)
    D[0, U_GEAR] = 1.0
    lg[0] = ug[0] = 1.0
    C[1, X_T_E_PREV], D[1, U_T_E] = -1.0, 1.0
    lg[1], ug[1] = -c.dT_e_max * c.dt, c.dT_e_max * c.dt
    C[2:, X_GEAR_PREV] = -c.shift_matrix()
    D[2:, U_GEAR] = np.eye(ng)
    lg[2:], ug[2:] = -ACADOS_INFTY, 0.0
    ocp.constraints.C, ocp.constraints.D, ocp.constraints.lg, ocp.constraints.ug = C, D, lg, ug

    # nonlinear path constraints: engine speed at the start and end of the interval, acceleration
    lh = np.array([c.w_e_idle, c.w_e_idle, -c.a_max * c.dt])
    uh = np.array([c.w_e_max, c.w_e_max, c.a_max * c.dt])
    ocp.constraints.lh, ocp.constraints.uh = lh, uh
    ocp.constraints.lh_0, ocp.constraints.uh_0 = lh.copy(), uh.copy()

    if SOFT_NONLINEAR_CONSTRAINTS:
        ns = lh.size
        ocp.constraints.idxsh = ocp.constraints.idxsh_0 = np.arange(ns)
        cost = ocp.cost
        cost.zl = cost.zu = cost.zl_0 = cost.zu_0 = np.full(ns, SLACK_PENALTY_L1)
        cost.Zl = cost.Zu = cost.Zl_0 = cost.Zu_0 = np.full(ns, SLACK_PENALTY_L2)

    # solver options
    opts = ocp.solver_options
    opts.N_horizon = N
    opts.tf = N * c.dt
    opts.integrator_type = "DISCRETE"
    opts.nlp_solver_type = "SQP"
    opts.hessian_approx = "EXACT"
    opts.qp_solver = "PARTIAL_CONDENSING_DAQP"
    opts.regularize_method = "PROJECT"
    opts.reg_adaptive_eps = True
    opts.cost_scaling = np.ones(N + 1)
    opts.nlp_solver_max_iter = 100
    opts.nlp_solver_tol_comp = 1e-6
    opts.nlp_solver_tol_eq = 1e-6
    opts.nlp_solver_tol_ineq = 1e-6
    opts.nlp_solver_tol_stat = 1e-5
    opts.qp_solver_iter_max = 1000
    opts.qp_solver_rel_subopt = 1e-5
    opts.qp_solver_abs_subopt = 1e-3

    solver = AcadosMixedIntegerOcpSolver(ocp, N_horizon_binary=N_HORIZON_BINARY)

    # the engine speed at the end of the last interval is not constrained in the original formulation
    last = solver.stage_index(N - 1)
    lh_last, uh_last = lh.copy(), uh.copy()
    lh_last[1], uh_last[1] = -ACADOS_INFTY, ACADOS_INFTY
    solver.constraints_set(last, "lh", lh_last)
    solver.constraints_set(last, "uh", uh_last)
    return solver


# ------------------------------------------------------------------------------------------------------------------
# Plant and reference
# ------------------------------------------------------------------------------------------------------------------
def create_plant(c: VehicleConfig) -> AcadosSimSolver:
    """Plant integrator (ERK with 4 stages, i.e. RK4) of x = [d, v] with u = [T_e, F_b] and parameter n."""
    x, u, n = ca.SX.sym("x", 2), ca.SX.sym("u", 2), ca.SX.sym("n")
    model = AcadosModel()
    model.name = "vehicle_plant"
    model.x = x
    model.xdot = ca.SX.sym("xdot", 2)
    model.u = u
    model.p = n
    model.f_expl_expr = vehicle_ode(c, x, ca.vertcat(u, n))

    sim = AcadosSim()
    sim.model = model
    sim.parameter_values = np.zeros(1)
    sim.solver_options.T = c.dt
    sim.solver_options.integrator_type = "ERK"
    sim.solver_options.num_stages = 4
    sim.solver_options.num_steps = c.N_int
    return AcadosSimSolver(sim, verbose=False)


class Vehicle:
    """Plant: position and velocity integrated with RK4. A step returns the fuel consumed, evaluated at the start of
    the interval as in the MPC cost, and the engine speed."""

    def __init__(self, c: VehicleConfig, integrator: AcadosSimSolver, d0: float, v0: float):
        self.c = c
        self.integrator = integrator
        self.x = np.array([d0, v0])

    def step(self, T_e: float, F_b: float, gear: int):
        c = self.c
        n = c.ratio(gear)
        w_e = engine_speed(self.x[1], n)
        fuel = fuel_rate(T_e, max(w_e, c.w_e_idle)) * c.dt
        self.x = self.integrator.simulate(x=self.x, u=np.array([T_e, F_b]), p=np.array([n]))
        return fuel, w_e


def episode_scenario(c: VehicleConfig, seed: int, length: int):
    """
    Initial velocity and reference of one evaluation episode, generated as in the original code (trajectory type 2,
    gymnasium-style generator): random initial speed, reference with five segments of constant acceleration.
    """
    rng = np.random.default_rng(seed)
    v0 = rng.uniform(c.v_min + 5, c.v_max - 5)

    n_segments = 5
    change_points = np.r_[0, np.sort(rng.integers(0, length - 1, size=n_segments - 1)), length - 1]
    v = rng.uniform(15, 25)
    slopes = np.r_[0.0, rng.uniform(-0.6, 0.6, size=n_segments - 2), 0.0]
    x_ref = np.zeros((length, 2))
    x_ref[0] = [0.0, v]
    for idx in range(n_segments):
        for k in range(change_points[idx], change_points[idx + 1]):
            v = np.clip(v + slopes[idx], 5, 28)
            x_ref[k + 1] = [x_ref[k, 0] + c.dt * v, v]
    return v0, x_ref


def initial_gear(c: VehicleConfig, v: float) -> int:
    """Highest gear in which the engine speed is within its limits at velocity v."""
    valid = [i for i in range(c.n_gears) if c.w_e_idle - 1e-6 <= engine_speed(v, c.ratio(i)) <= c.w_e_max + 1e-6]
    if not valid:
        raise ValueError(f"No feasible gear at v = {v}.")
    return valid[-1]


def one_hot(c: VehicleConfig, gear: int):
    e = np.zeros(c.n_gears)
    e[gear] = 1.0
    return e


# ------------------------------------------------------------------------------------------------------------------
# Closed loop
# ------------------------------------------------------------------------------------------------------------------
def nominal_guess(plant: AcadosSimSolver, c: VehicleConfig, x0):
    """Hold the initial speed in the initial gear (cruise torque, no braking) as initial guess."""
    gear = int(np.argmax(x0[X_GEAR_PREV]))
    v = x0[1]
    T_e = np.clip((c.C_wind * v**2 + c.m * c.g * (c.mu * np.cos(c.alpha) + np.sin(c.alpha))) / c.ratio(gear),
                  c.T_e_idle, c.T_e_max)
    u = np.r_[T_e, 0.0, one_hot(c, gear)]
    xs, x = [x0], x0
    for _ in range(N):
        x_vehicle = plant.simulate(x=x[X_VEHICLE], u=np.array([T_e, 0.0]), p=np.array([c.ratio(gear)]))
        x = np.r_[x_vehicle, T_e, one_hot(c, gear)]
        xs.append(x)
    return np.array(xs), np.tile(u, (N, 1))


def snap_gears(solver: AcadosMixedIntegerOcpSolver, c: VehicleConfig, n_stages: int):
    """Round the gears of the current u trajectory to one-hot vectors at the stages 0..n_stages-1. After a failed
    MIQP, the binaries can be off by the QP tolerance, and fixing them requires exact values."""
    us = solver.get_flat("u").reshape(N, -1)
    us[:n_stages, U_GEAR] = np.eye(c.n_gears)[np.argmax(us[:n_stages, U_GEAR], axis=1)]
    solver.set_flat("u", us)


def run_episode(solver: AcadosMixedIntegerOcpSolver, plant: AcadosSimSolver, c: VehicleConfig, seed: int):
    v0, x_ref = episode_scenario(c, seed, EPISODE_LENGTH + N + 1)
    vehicle = Vehicle(c, plant, 0.0, v0)
    gear = initial_gear(c, v0)

    X, U, G, W, F, R, status_list = [vehicle.x], [], [], [], [], [], []
    x = np.r_[vehicle.x, c.T_e_idle, one_hot(c, gear)]

    xs, us = nominal_guess(plant, c, x)
    solver.reset()
    solver.set_flat("x", xs)
    solver.set_flat("u", us)
    preparation_times, feedback_times = [], []
    Q = np.diag(c.Q)

    for k in range(EPISODE_LENGTH):
        solver.set_flat("p", x_ref[k:k + N + 1])

        # Preparation phase: solve the NLP with the binaries of the shifted solution fixed, at the predicted
        # state, i.e. the initial state of the shifted solution
        phase_start = perf_counter()
        n_fixed = N_HORIZON_BINARY - 1 if k > 0 else N_HORIZON_BINARY
        snap_gears(solver, c, n_fixed)
        solver.solve_for_x0_fixed_binaries(solver.get(0, "x"), fail_on_nonzero_status=False,
                                           print_stats_on_failure=False, N_horizon_binary=n_fixed)
        preparation_times.append(perf_counter() - phase_start)

        # Feedback phase: set the measured state and solve one MIQP
        phase_start = perf_counter()
        u0 = solver.solve_for_x0(x, fail_on_nonzero_status=False, print_stats_on_failure=False)
        feedback_times.append(perf_counter() - phase_start)
        status = solver.status
        status_list.append(status)

        T_e, F_b = u0[0], u0[1]
        gear = int(np.argmax(u0[U_GEAR]))

        error = vehicle.x - x_ref[k]
        stage_cost = c.tracking_weight * error @ Q @ error
        fuel, w_e = vehicle.step(T_e, F_b, gear)

        x = np.r_[vehicle.x, T_e, one_hot(c, gear)]
        X.append(vehicle.x)
        U.append([T_e, F_b])
        G.append(gear)
        W.append(w_e)
        F.append(fuel)
        R.append(stage_cost + fuel)

        solver.shift_solution()

        print(f"k={k:3d}  status={status}  gear={gear + 1}  T_e={T_e:6.1f}  F_b={F_b:7.1f}  "
              f"v={X[-2][1]:5.2f} (ref {x_ref[k, 1]:5.2f})  w_e={w_e:6.0f}  fuel={fuel:5.2f}")

    print("\nSolver phase timing (wall-clock):")
    for phase_name, durations in (("Feedback", feedback_times), ("Preparation", preparation_times)):
        times = np.asarray(durations)
        print(f"  {phase_name}: {times.size} calls, total={times.sum():.3f} s, "
              f"mean={times.mean() * 1e3:.2f} ms, median={np.median(times) * 1e3:.2f} ms, "
              f"max={times.max() * 1e3:.2f} ms")

    return dict(X=np.array(X), U=np.array(U), G=np.array(G), W=np.array(W), F=np.array(F), R=np.array(R),
                x_ref=x_ref[:EPISODE_LENGTH + 1], status=np.array(status_list),
                preparation_times=np.array(preparation_times), feedback_times=np.array(feedback_times))


def plot(c: VehicleConfig, res, title=""):
    t = np.arange(EPISODE_LENGTH) * c.dt
    t_x = np.arange(EPISODE_LENGTH + 1) * c.dt

    fig, ax = plt.subplots(5, 1, sharex=True, figsize=(9, 11))
    ax[0].set_title(title)
    ax[0].plot(t_x, res["x_ref"][:, 1], "k--", label="reference")
    ax[0].plot(t_x, res["X"][:, 1], label="vehicle")
    ax[0].set_ylabel("v [m/s]")
    ax[0].legend()
    ax[1].plot(t_x, res["X"][:, 0] - res[r"x_ref"][:, 0])
    ax[1].set_ylabel(r"$d - d_{\mathrm{ref}}$ [m]")
    ax[2].step(t, res["G"] + 1, where="post")
    ax[2].set_ylabel("gear")
    ax[2].set_yticks(range(1, c.n_gears + 1))
    ax[3].plot(t, res["U"][:, 0], label="$T_e$ [Nm]")
    ax[3].plot(t, res["U"][:, 1] / 100, label="$F_b$ [100 N]")
    ax[3].set_ylabel("inputs")
    ax[3].legend()
    ax[4].plot(t, res["W"])

    for bound in (c.w_e_idle, c.w_e_max):
        ax[4].axhline(bound, color="k", linestyle=":")
    ax[4].set_ylabel("$w_e$ [rpm]")
    ax[4].set_xlabel("time [s]")
    ax[0].set_xlim(t_x[0], t_x[-1])
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()


def plot_timings(results):
    """Boxplots of the preparation and feedback times over all simulation steps of all episodes."""
    times_ms = [1e3 * np.concatenate([res[key] for res in results]) for key in ("preparation_times", "feedback_times")]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(times_ms, widths=0.5)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["preparation", "feedback"])
    ax.set_yscale("log")
    ax.set_ylabel("computation time [ms]")
    ax.set_title(f"{times_ms[0].size} simulation steps, {len(results)} episode(s)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()


def main():
    c = VehicleConfig()
    solver = create_solver(c)
    plant = create_plant(c)
    seeds = list(map(int, np.random.SeedSequence(EVALUATION_SEED).generate_state(max(EPISODES) + 1)))

    results = []
    for episode in EPISODES:
        print(f"\n--- episode {episode} ---")
        res = run_episode(solver, plant, c, seeds[episode])
        print(f"\nepisode {episode}: cost {res['R'].sum():.2f}, fuel {res['F'].sum():.2f} g, "
              f"gear shifts {int(np.count_nonzero(np.diff(res['G'])))}, "
              f"QP/NLP failures {int(np.sum(res['status'] != 0))}/{EPISODE_LENGTH}")

        if episode in PLOT_EPISODES:
            plot(c, res, title=f"episode {episode}")

        results.append(res)
    plot_timings(results)
    plt.show()


if __name__ == "__main__":
    main()
