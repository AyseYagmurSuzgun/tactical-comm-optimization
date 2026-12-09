"""Genel amaçlı PSO ve GA: [0,1)^dim uzayında fitness(x) değerini maksimize eder."""
import numpy as np


def pso_opt(fitness, dim, rng, n_particles=30, iters=100, w_start=0.9, w_end=0.4, c1=1.5, c2=1.5):
    vmax = 0.2
    pos = rng.random((n_particles, dim))
    vel = rng.uniform(-vmax, vmax, (n_particles, dim)) * 0.1
    fit = np.array([fitness(p) for p in pos])
    pbest, pbest_fit = pos.copy(), fit.copy()
    g = int(np.argmax(fit)); gbest, gbest_fit = pos[g].copy(), fit[g]
    history = [gbest_fit]
    for t in range(iters):
        w = w_start - (w_start - w_end) * t / max(1, iters - 1)
        r1, r2 = rng.random((n_particles, dim)), rng.random((n_particles, dim))
        vel = np.clip(w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos), -vmax, vmax)
        pos = np.clip(pos + vel, 0.0, 1.0 - 1e-9)
        fit = np.array([fitness(p) for p in pos])
        better = fit > pbest_fit
        pbest[better], pbest_fit[better] = pos[better], fit[better]
        g = int(np.argmax(pbest_fit))
        if pbest_fit[g] > gbest_fit:
            gbest, gbest_fit = pbest[g].copy(), pbest_fit[g]
        history.append(gbest_fit)
    return gbest, float(gbest_fit), np.array(history)


def ga_opt(fitness, dim, rng, pop_size=30, gens=100, p_cx=0.9, p_mut=0.15, sigma=0.1,
           elite=2, tour=3, alpha=0.3):
    pop = rng.random((pop_size, dim))
    fit = np.array([fitness(p) for p in pop])
    best_x, best_fit = pop[np.argmax(fit)].copy(), fit.max()
    history = [best_fit]
    for _ in range(gens):
        order = np.argsort(-fit)
        new_pop = [pop[i].copy() for i in order[:elite]]
        while len(new_pop) < pop_size:
            parents = []
            for _p in range(2):
                cand = rng.integers(0, pop_size, tour)
                parents.append(pop[cand[np.argmax(fit[cand])]])
            a, b = parents
            if rng.random() < p_cx:
                d = np.abs(a - b)
                child = rng.uniform(np.minimum(a, b) - alpha * d, np.maximum(a, b) + alpha * d)
            else:
                child = a.copy()
            mut = rng.random(dim) < p_mut
            child = child + mut * rng.normal(0, sigma, dim)
            new_pop.append(np.clip(child, 0.0, 1.0 - 1e-9))
        pop = np.array(new_pop)
        fit = np.array([fitness(p) for p in pop])
        if fit.max() > best_fit:
            best_fit, best_x = fit.max(), pop[np.argmax(fit)].copy()
        history.append(best_fit)
    return best_x, float(best_fit), np.array(history)