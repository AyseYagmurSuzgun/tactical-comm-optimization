"""Genetik Algoritma (gerçek kodlu)."""
import numpy as np


def ga(bank, K, rng, pop_size=30, gens=100, p_cx=0.9, p_mut=0.15, sigma_frac=0.1,
       elite=2, tour=3, alpha=0.3):
    dim, lo, hi = 2 * K, 0.0, bank.size_x

    def fitness(x):
        return bank.objective(bank.snap(x.reshape(K, 2)))

    pop = rng.uniform(lo, hi, (pop_size, dim))
    fit = np.array([fitness(p) for p in pop])
    history = [fit.max()]
    best_x, best_fit = pop[np.argmax(fit)].copy(), fit.max()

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
            child = child + mut * rng.normal(0, sigma_frac * (hi - lo), dim)
            new_pop.append(np.clip(child, lo, hi - 1e-6))
        pop = np.array(new_pop)
        fit = np.array([fitness(p) for p in pop])
        if fit.max() > best_fit:
            best_fit, best_x = fit.max(), pop[np.argmax(fit)].copy()
        history.append(best_fit)

    return bank.snap(best_x.reshape(K, 2)), float(best_fit), np.array(history)