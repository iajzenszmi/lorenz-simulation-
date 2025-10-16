#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

def l96(x, F):
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F

def rk4_step(f, x, dt, *fargs):
    k1 = f(x, *fargs)
    k2 = f(x + 0.5*dt*k1, *fargs)
    k3 = f(x + 0.5*dt*k2, *fargs)
    k4 = f(x + dt*k3, *fargs)
    return x + dt*(k1 + 2*k2 + 2*k3 + k4)/6.0

@dataclass
class L96Config:
    N: int = 36
    F: float = 8.0
    dt: float = 0.01
    spinup: int = 4000
    steps: int = 12000

def integrate_l96(cfg: L96Config, x0=None):
    if x0 is None:
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, cfg.N)
        x[0] += cfg.F
    else:
        x = np.array(x0, dtype=float)
    for _ in range(cfg.spinup):
        x = rk4_step(l96, x, cfg.dt, cfg.F)
    traj = np.empty((cfg.steps, cfg.N), dtype=float)
    for n in range(cfg.steps):
        x = rk4_step(l96, x, cfg.dt, cfg.F)
        traj[n] = x
    return traj

def largest_lyapunov(traj, cfg: L96Config, reorth_every=5, eps0=1e-8):
    x_ref = traj[0].copy()
    x_pert = x_ref + eps0 * np.eye(1, cfg.N, 0).ravel()
    sums = []
    times = []
    accum = 0.0
    count = 0
    for i, _ in enumerate(traj[1:], start=1):
        x_ref = rk4_step(l96, x_ref, cfg.dt, cfg.F)
        x_pert = rk4_step(l96, x_pert, cfg.dt, cfg.F)
        if i % reorth_every == 0:
            delta = x_pert - x_ref
            d = np.linalg.norm(delta)
            if d > 0:
                accum += np.log(d/eps0)
                count += 1
                x_pert = x_ref + eps0 * (delta / d)
                times.append(i * cfg.dt)
                sums.append(accum / (count * cfg.dt * reorth_every))
    lle = sums[-1] if sums else np.nan
    return np.array(times), np.array(sums), float(lle)

def main():
    cfg = L96Config()
    traj = integrate_l96(cfg)
    t = np.arange(traj.shape[0]) * cfg.dt
    # Plot time series
    plt.figure(figsize=(9,4))
    plt.plot(t, traj[:,0], linewidth=1.0)
    plt.xlabel("Time")
    plt.ylabel("x[0]")
    plt.title("Lorenz-96: Time series")
    plt.tight_layout()
    plt.show()

    # Attractor projection
    plt.figure(figsize=(5,5))
    plt.plot(traj[:,0], traj[:,1], linewidth=0.5)
    plt.xlabel("x[0]")
    plt.ylabel("x[1]")
    plt.title("Lorenz-96: Attractor projection")
    plt.tight_layout()
    plt.show()

    # Largest Lyapunov exponent estimate
    times, lambdas, lle = largest_lyapunov(traj, cfg)
    plt.figure(figsize=(9,4))
    plt.plot(times, lambdas, linewidth=1.0)
    plt.xlabel("Time")
    plt.ylabel("lambda1 estimate")
    plt.title(f"Largest Lyapunov Exponent (approx) = {lle:.3f}")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
