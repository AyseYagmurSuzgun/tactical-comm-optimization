"""Parçacık Sürü Optimizasyonu (PSO)."""
import numpy as np


def pso(bank, K, rng, n_particles=30, iters=100, w_start=0.9, w_end=0.4, c1=1.5, c2=1.5):
    dim, lo, hi = 2 * K, 0.0, bank.size_x
    vmax = 0.2 * (hi - lo)

    def fitness(x):
        return bank.objective(bank.snap(x.reshape(K, 2)))

    pos = rng.uniform(lo, hi, (n_particles, dim))
    vel = rng.uniform(-vmax, vmax, (n_particles, dim)) * 0.1
    fit = np.array([fitness(p) for p in pos])
    pbest, pbest_fit = pos.copy(), fit.copy()
    g = int(np.argmax(fit))
    gbest, gbest_fit = pos[g].copy(), fit[g]
    history = [gbest_fit]

    for t in range(iters):
        w = w_start - (w_start - w_end) * t / max(1, iters - 1)
        r1, r2 = rng.random((n_particles, dim)), rng.random((n_particles, dim))
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        vel = np.clip(vel, -vmax, vmax)
        pos = np.clip(pos + vel, lo, hi - 1e-6)
        fit = np.array([fitness(p) for p in pos])
        better = fit > pbest_fit
        pbest[better], pbest_fit[better] = pos[better], fit[better]
        g = int(np.argmax(pbest_fit))
        if pbest_fit[g] > gbest_fit:
            gbest, gbest_fit = pbest[g].copy(), pbest_fit[g]
        history.append(gbest_fit)

    return bank.snap(gbest.reshape(K, 2)), float(gbest_fit), np.array(history)