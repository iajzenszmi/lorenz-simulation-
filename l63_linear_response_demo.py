l63_linear_response_demo.py

#!/usr/bin/env python3
"""
Estimate the steady-state Linear Response Matrix (LRM) for the Lorenz-63 system
by direct simulation with weak, time-invariant forcings.

We compute columns of L by central differences:
   L[:,j] ≈ ( <x>_{+ε e_j} - <x>_{-ε e_j} ) / (2 ε)
where <x> is the long-time mean state vector under constant forcing.

References/Context:
- "Steady-State Linear Response Matrix of the Lorenz-63 System" (JAS, 2025).
  Early online / preprint discusses a negative l_zz eigenvalue. See abstract.
"""

import argparse
import numpy as np

def lorenz63_rhs(state, sigma, rho, beta, forcing):
    x, y, z = state
    fx, fy, fz = forcing
    dx = sigma * (y - x) + fx
    dy = x * (rho - z) - y + fy
    dz = x * y - beta * z + fz
    return np.array([dx, dy, dz], dtype=float)

def rk4_step(state, dt, sigma, rho, beta, forcing):
    k1 = lorenz63_rhs(state, sigma, rho, beta, forcing)
    k2 = lorenz63_rhs(state + 0.5*dt*k1, sigma, rho, beta, forcing)
    k3 = lorenz63_rhs(state + 0.5*dt*k2, sigma, rho, beta, forcing)
    k4 = lorenz63_rhs(state + dt*k3,     sigma, rho, beta, forcing)
    return state + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)

def integrate_mean(forcing, dt, t_spin, t_mean, sigma, rho, beta, x0):
    """
    Integrate with RK4; discard spin-up, then return time-mean over t_mean.
    """
    n_spin = int(np.round(t_spin / dt))
    n_mean = int(np.round(t_mean / dt))

    s = np.array(x0, dtype=float)
    for _ in range(n_spin):
        s = rk4_step(s, dt, sigma, rho, beta, forcing)

    acc = np.zeros(3)
    for _ in range(n_mean):
        s = rk4_step(s, dt, sigma, rho, beta, forcing)
        acc += s
    return acc / n_mean

def estimate_L(eps, dt, t_spin, t_mean, sigma, rho, beta, x0):
    """
    Estimate L by central differences along each forcing axis.
    """
    L = np.zeros((3,3))
    eye = np.eye(3)

    for j in range(3):
        f_plus  =  eps * eye[j]
        f_minus = -eps * eye[j]
        m_plus  = integrate_mean(f_plus,  dt, t_spin, t_mean, sigma, rho, beta, x0)
        m_minus = integrate_mean(f_minus, dt, t_spin, t_mean, sigma, rho, beta, x0)
        col = (m_plus - m_minus) / (2.0 * eps)
        L[:, j] = col
    return L

def main():
    ap = argparse.ArgumentParser(description="Lorenz-63 steady-state linear response matrix demo")
    ap.add_argument("--sigma", type=float, default=10.0, help="Lorenz-63 sigma")
    ap.add_argument("--rho",   type=float, default=28.0,  help="Lorenz-63 rho")
    ap.add_argument("--beta",  type=float, default=8.0/3.0, help="Lorenz-63 beta")
    ap.add_argument("--dt",    type=float, default=0.01,  help="Time step (s)")
    ap.add_argument("--tspin", type=float, default=200.0, help="Spin-up duration")
    ap.add_argument("--tmean", type=float, default=800.0, help="Averaging duration")
    ap.add_argument("--eps",   type=float, default=0.5,   help="Forcing magnitude ε for finite differences")
    ap.add_argument("--seed",  type=int,   default=1,     help="Random seed for initial condition jitter")
    ap.add_argument("--x0",    type=float, nargs=3, default=[1.0, 1.0, 1.0],
                    help="Initial state (x0 y0 z0)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    # tiny jitter helps avoid atypical transients exactly on symmetry
    x0 = np.array(args.x0, dtype=float) + 1e-6 * rng.standard_normal(3)

    L = estimate_L(
        eps=args.eps, dt=args.dt, t_spin=args.tspin, t_mean=args.tmean,
        sigma=args.sigma, rho=args.rho, beta=args.beta, x0=x0
    )

    # Eigen-analysis
    w, V = np.linalg.eig(L)

    np.set_printoptions(precision=6, suppress=True)
    print("\nEstimated steady-state Linear Response Matrix L (units: mean-state units per unit forcing):")
    print(L)
    print("\nEigenvalues of L:")
    print(w)

    # Quick sanity: response to a sample small forcing vector
    f_test = np.array([0.2, -0.1, 0.3])
    delta_mean_pred = L @ f_test
    print("\nPredicted mean-state shift for f_test = [0.2, -0.1, 0.3]:")
    print(delta_mean_pred)

    print("\nNotes:")
    print("- Increase --tspin and especially --tmean for tighter estimates (reduces sampling error).")
    print("- Reduce --eps if you want more linear regime; increase if the signal is too noisy.")
    print("- With sufficient averaging, the z-column often yields a small NEGATIVE diagonal entry,")
    print("  consistent with reports of a negative l_zz eigenvalue/sign in the literature.")
    print("- Because Lorenz-63 is chaotic, different seeds / run lengths will vary; focus on sign/scale.")

if __name__ == "__main__":
    main()
