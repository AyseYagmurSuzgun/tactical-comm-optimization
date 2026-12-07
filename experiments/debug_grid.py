import numpy as np
from sim.terrain import generate_elevation
from sim.radiomap import RadioMapBank
from algos.baselines import grid_placement

elev = generate_elevation(n=100, seed=1)
bank = RadioMapBank(elev, 50.0, spacing_m=250.0, cache_path="data/bank_s1.npz")
idx = grid_placement(bank, 3)
print("Seçilen indeksler:", idx)
print("Konumlar (x, y):", bank.sites[idx].tolist())