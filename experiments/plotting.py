"""Ortak çizim fonksiyonları."""
import numpy as np


def plot_placement(ax, bank, idx, users, title):
    W = bank.size_x
    sinr = bank.sinr_map_db(idx)
    im = ax.imshow(sinr, origin="lower", extent=[0, W, 0, W], cmap="RdYlGn", vmin=-10, vmax=30)
    xs = (np.arange(sinr.shape[1]) + 0.5) * bank.res
    ax.contour(xs, xs, sinr, levels=[5], colors="k", linewidths=0.8)
    ax.scatter(users[:, 0], users[:, 1], s=8, c="k")
    p = bank.sites[bank.site_of(idx)]
    ax.scatter(p[:, 0], p[:, 1], marker="^", s=110, c="blue", edgecolors="w")
    m = bank.evaluate(idx)
    ax.set_title(f"{title}\nJ={bank.objective(idx):.3f} | alan %{m['coverage_area']*100:.0f} | "
                 f"kullanıcı %{m['coverage_users']*100:.0f} | {m['total_throughput_mbps']:.0f} Mbps",
                 fontsize=8.5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    return im


def plot_fleet(ax, bank, prob, idx_movable, users, title):
    """Karma filo: SINR haritası, bağlantılar (SNR >= eşik), baz (siyah kare), kara (mavi üçgen), İHA (kırmızı elmas)."""
    from sim.fleet import BH_SNR_MIN_DB
    full = prob.full(idx_movable)
    W = bank.size_x
    sinr = bank.sinr_map_db(full)
    im = ax.imshow(sinr, origin="lower", extent=[0, W, 0, W], cmap="RdYlGn", vmin=-10, vmax=30)
    xs = (np.arange(sinr.shape[1]) + 0.5) * bank.res
    ax.contour(xs, xs, sinr, levels=[5], colors="k", linewidths=0.8)
    ax.scatter(users[:, 0], users[:, 1], s=8, c="k")
    pos = bank.sites[bank.site_of(full)]
    snr = prob.link_snr_db(full)
    for a in range(len(full)):
        for c in range(a + 1, len(full)):
            if snr[a, c] >= BH_SNR_MIN_DB:
                ax.plot([pos[a, 0], pos[c, 0]], [pos[a, 1], pos[c, 1]], color="white", lw=1.6, ls="--")
    ax.scatter(*pos[0], marker="s", s=120, c="black", edgecolors="w", zorder=5)
    for k, t in enumerate(prob.types, start=1):
        if t == "kara":
            ax.scatter(*pos[k], marker="^", s=120, c="blue", edgecolors="w", zorder=5)
        else:
            ax.scatter(*pos[k], marker="D", s=100, c="red", edgecolors="w", zorder=5)
            ax.annotate(f"{bank.heights[int(bank.level_of(full[k]))]:.0f} m", pos[k], xytext=(6, 6),
                        textcoords="offset points", fontsize=8, color="black",
                        bbox=dict(fc="white", alpha=0.7, pad=1))
    m = prob.metrics(idx_movable)
    ax.set_title(f"{title}\nJ={m['J']:.3f} | alan %{m['coverage_area']*100:.0f} | kullanıcı %{m['coverage_users']*100:.0f} | "
                 f"bağlantı {'tamam' if m['backhaul_ok'] else 'KOPUK'}", fontsize=8.5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    return im