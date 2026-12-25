# Issue 023: where the unfinished relaxation runs still move: D (lc.relax + damped D_damp.npz) and the 015 deck (lc.relax +
# node coordinates of its lc.inp as 015_nodes3.txt). Run in the directory holding those files.
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REL, DMP, INK, MUTE, GRID = "#257de0", "#f47230", "#333333", "#777777", "#e5e5e5"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.titlesize": 11})
def relax(f):
    a = np.loadtxt(f, delimiter=",", comments="#"); v = {}
    for row in a:
        v.setdefault(int(row[0]), [row[2], row[3], 0., 0.])[1 + int(row[1])] = row[5]
    return np.array([[k] + x for k, x in v.items()])
fig = plt.figure(figsize=(14, 5.2))
gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.15)
# D
M = np.load("D_damp.npz"); xy = M["xy"]; f = int(np.argmin(np.abs(M["t"] - 1.618125)))
V = relax("D.relax"); sp = np.hypot(V[:, 3], V[:, 4]); mv = sp > 0.1 * sp.max()
ax = fig.add_subplot(gs[0])
win = (np.abs(xy[:, 0]) < 800) & (xy[:, 1] > -460)
ax.scatter(xy[win, 0], xy[win, 1], s=0.6, c="#d9d9d9", lw=0)
p = win & (M["pe"][f] > 1e-4)
ax.scatter(xy[p, 0], xy[p, 1], s=6, c=DMP, lw=0, label=f"damping run: yielded rock at 61.8 % release ({p.sum()} nodes)")
ax.scatter(V[mv, 1], V[mv, 2], s=10, c=REL, lw=0, label=f"relaxation: still moving at 56.5-61.5 % ({mv.sum()} nodes, top 10 % speed)")
ax.set_xlim(-800, 800); ax.set_ylim(-460, 8); ax.set_aspect(1.3)
ax.set_xlabel("x (m)"); ax.set_ylabel("depth y (m)")
ax.set_title("D: 1000 m tube, 100 m roof, 9.6 MPa squeeze applied at once\n"
             "Stuck at 56.5 % release since Fri 11:38\nout-of-balance 0.3-25 % (target 0.001 %)", loc="left")
ax.legend(frameon=False, loc="lower left", fontsize=8.5, markerscale=1.8)
# 015
N = np.loadtxt("015_nodes3.txt", delimiter=",")
V = relax("015.relax"); sp = np.hypot(V[:, 3], V[:, 4])
ax = fig.add_subplot(gs[1])
w = (np.abs(N[:, 1]) < 70) & (N[:, 2] > -235) & (N[:, 2] < -160)
ax.scatter(N[w, 1], N[w, 2], s=3, c="#cfcfcf", lw=0)
sc = ax.scatter(V[:, 1], V[:, 2], s=28, c=REL, lw=0, label="relaxation: nodes still moving (arrows: direction, length ~ speed)")
ax.quiver(V[:, 1], V[:, 2], V[:, 3], V[:, 4], color=REL, angles="xy", scale_units="xy", scale=sp.max() / 9, width=0.004)
i = int(np.argmin(np.abs(V[:, 0] - 195)))
ax.annotate("node 195", (V[i, 1], V[i, 2]), (35, -222), color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.8))
ax.set_xlim(-70, 70); ax.set_ylim(-235, -160); ax.set_aspect(1)
ax.set_xlabel("x (m)"); ax.set_ylabel("depth y (m)")
ax.set_title("015 test deck: 800 m tube, 200 m roof, no squeeze\n"
             "Stuck at 81.5 % release since Fri 23:57; proof:\nno rest possible past 84.65 % (chunk at node 195)", loc="left")
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
ax.text(-66, -232, "tube (empty) below the crown at y = -200", color=MUTE, fontsize=8.5)
fig.suptitle("Relaxation runs that do not come to rest.  As of 2026-12-06 12:00", x=0.01, ha="left", fontsize=12.5)
fig.text(0.01, -0.02, "Grey dots: mesh nodes. Moving nodes are from the relaxation solver's last unfinished increment (lc.relax on buildhost, issue023_relaxation/cases). "
         "D's damped run (issue025_stabilize/runs/D_default, 2026-12-03) reached full release.", fontsize=8.5, color="#666666")
fig.savefig("023-relax-unsettled-D-015.png", dpi=100, bbox_inches="tight")
