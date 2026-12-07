"""Ortak çizim fonksiyonu."""
import numpy as np


def plot_placement(ax, bank, idx, users, title):
    W = bank.size_x
    sinr = bank.sinr_map_db(idx)
    im = ax.imshow(sinr, origin="lower", extent=[0, W, 0, W], cmap="RdYlGn", vmin=-10, vmax=30)
    xs = (np.arange(sinr.shape[1]) + 0.5) * bank.res
    ax.contour(xs, xs, sinr, levels=[5], colors="k", linewidths=0.8)
    ax.scatter(users[:, 0], users[:, 1], s=8, c="k")
    p = bank.sites[np.asarray(idx)]
    ax.scatter(p[:, 0], p[:, 1], marker="^", s=110, c="blue", edgecolors="w")
    m = bank.evaluate(idx)
    ax.set_title(f"{title}\nJ={bank.objective(idx):.3f} | alan %{m['coverage_area']*100:.0f} | "
                 f"kullanıcı %{m['coverage_users']*100:.0f} | {m['total_throughput_mbps']:.0f} Mbps",
                 fontsize=8.5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    return im