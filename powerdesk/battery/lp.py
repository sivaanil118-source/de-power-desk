"""Best daily schedule for a battery that knows (or forecasts) the 24 prices of one day.

Decision vector x = [c_1..c_n, d_1..d_n, s_1..s_n]
    c_t  charging power (MW, bought from the market)
    d_t  discharging power (MW, sold to the market)
    s_t  energy stored at the end of step t (MWh)
Maximise sum_t p_t * (d_t - c_t) * dt, written as minimising its negative for linprog.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from powerdesk.config import BatteryParams


@dataclass
class DayResult:
    charge: np.ndarray
    discharge: np.ndarray
    soc: np.ndarray
    profit: float
    used_milp: bool


def solve_day(prices, bp=BatteryParams(), dt=1.0):
    """Solve one day. dt = 1 for hourly prices, 0.25 for quarter-hour prices."""
    p = np.asarray(prices, float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or dt <= 0:
        raise ValueError("Expected finite prices and positive duration")
    n = len(p)
    eta = np.sqrt(bp.efficiency)
    eye = np.eye(n)
    # Energy balance, one row per step: s_t - s_(t-1) - eta*dt*c_t + dt/eta*d_t = 0.
    # Half the round-trip loss is paid going in, half coming out (eta = sqrt(efficiency)).
    # Row 1 has no s_0 column, so the starting energy moves to the right-hand side.
    balance = np.hstack([-eta*dt*eye, dt/eta*eye, eye-np.eye(n, k=-1)])
    rhs = np.zeros(n)
    rhs[0] = bp.initial*bp.energy
    # Limit internal discharged energy to the daily cycle allowance.
    cycle = np.r_[np.zeros(n), np.full(n, dt/eta), np.zeros(n)]
    cap = bp.cycles*bp.energy
    cost = np.r_[p*dt, -p*dt, np.zeros(n)]
    # Power limits for c and d, capacity for s, and the last s pinned to the start level,
    # so every day starts and ends at the same state of charge.
    bounds = [(0, bp.power)]*(2*n) + [(0, bp.energy)]*(n-1) + [(rhs[0], rhs[0])]
    res = linprog(cost, A_eq=balance, b_eq=rhs, A_ub=cycle[None, :],
                  b_ub=[cap], bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    # At negative prices the LP can charge and discharge in the same hour and get paid to
    # waste energy as losses. A real battery cannot, so then re-solve with one binary
    # mode variable z_t per step: c_t <= P*z_t and d_t <= P*(1 - z_t).
    binary = bool(np.any(np.minimum(res.x[:n], res.x[n:2*n]) > 1e-7))
    if binary:
        # z=1 permits charging, z=0 permits discharging.
        z = np.zeros_like(eye)
        mode = np.block([[eye, z, z, -bp.power*eye],
                         [z, eye, z, bp.power*eye]])
        lo, hi = np.array(bounds + [(0, 1)]*n).T
        res = milp(np.r_[cost, np.zeros(n)], bounds=Bounds(lo, hi),
                   integrality=np.r_[np.zeros(3*n), np.ones(n)],
                   constraints=[
                       LinearConstraint(np.hstack([balance, z]), rhs, rhs),
                       LinearConstraint(np.r_[cycle, np.zeros(n)], -np.inf, cap),
                       LinearConstraint(mode, -np.inf, np.r_[np.zeros(n), np.full(n, bp.power)])],
                   options={"mip_rel_gap": 0.0})
        if not res.success:
            raise RuntimeError(res.message)
    c, d, s = np.split(res.x[:3*n], 3)
    if (np.minimum(c, d) > 1e-6).any():
        raise RuntimeError("Simultaneous dispatch")
    return DayResult(c, d, s, float(-res.fun), binary)


def settle(schedule, actual, dt=1.0):
    """Cash from a fixed schedule at the prices that actually cleared."""
    return float(np.dot(schedule.discharge-schedule.charge, actual)*dt)
