import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
L = open("caseA.inp").read().split("\n")
i0 = next(i for i, l in enumerate(L) if l.startswith("*ELEMENT"))
els = []
for l in L[i0 + 1:]:
    if l.startswith("*"): break
    els.append([int(v) for v in l.split(",")[1:5]])
els = np.array(els)
r = {d: np.load(f"{d}.npz") for d in ("mt_4", "inc_0.02", "inc_0.01")}
ids, xy = r["mt_4"]["ids"], r["mt_4"]["xy"]
pos = np.full(ids.max() + 1, -1); pos[ids] = np.arange(len(ids))
poly = xy[pos[els]]
ref = r["inc_0.01"]["pe"][-1] > 1e-4
fig, axs = plt.subplots(2, 1, figsize=(12, 7.5), constrained_layout=True)
for ax, (d, lab) in zip(axs, (("mt_4", "max load step 5% (what the chains use)"), ("inc_0.02", "max load step 2%"))):
    a = r[d]["pe"][-1] > 1e-4
    ax.add_collection(PolyCollection(poly, facecolor="#eeeeee", edgecolor="#d4d4d4", lw=0.25))
    for m, c, n in ((a & ref, "#555555", "yielded in both"), (a & ~ref, "#f28e2b", f"yielded only at {lab.split()[3]}"),
                    (~a & ref, "#1f77b4", "yielded only at 1%")):
        ax.scatter(xy[m, 0], xy[m, 1], s=14, c=c, label=f"{n} ({m.sum()})", edgecolors="white", linewidths=0.4, zorder=3)
    ax.set_xlim(-230, 230); ax.set_ylim(-95, 5); ax.set_aspect("equal")
    ax.set_title(f"Damped case A, {lab}, vs 1%: nodes with plastic strain > 1e-4 at the end of the release", fontsize=10, loc="left")
    ax.legend(fontsize=8, loc="lower left", frameon=False); ax.tick_params(labelsize=8); ax.set_ylabel("y (m)", fontsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.suptitle("Load-step size check, fork issue 028 (runs of 2026-12-11, buildhost). Crown movement: 13.8 cm at 5%, 14.7 at 2%, 14.9 at 1%",
             fontsize=10)
fig.savefig("caseA_stepsize_20261211.png", dpi=130, bbox_inches="tight")
