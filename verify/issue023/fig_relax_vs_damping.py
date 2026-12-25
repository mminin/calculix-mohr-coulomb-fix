# Issue 023: relaxation vs default damping (issue 025) on cases B, C, A; run in a dir holding {A,B,C}_{relax,damp}.npz
# made by verify/issue023/frd_frames.py from lc.frd (issue023_relaxation/cases) and job.frd (issue025_stabilize/runs/*_default).
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REL, DMP, BOTH, INK, MUTE, GRID = "#257de0", "#f47230", "#333333", "#333333", "#777777", "#e5e5e5"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.titlesize": 11})
cases = [("B", "B: 800 m tube, 100 m roof, 7.6 MPa squeeze", 2.0, 2.0, 100, "finished, full release"),
         ("C", "C: 800 m tube, 200 m roof, 8.9 MPa squeeze", 2.0, 2.0, 200, "finished, full release"),
         ("A", "A: 800 m tube, 50 m roof, 6.1 MPa squeeze", 1.915, 1.907382812, 50, "relaxation still running: 91.5 % released")]
fig = plt.figure(figsize=(14, 12.5))
gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.25], hspace=0.5, wspace=0.18)
for r, (k, title, tr, td, D, note) in enumerate(cases):
    R, M = np.load(f"{k}_relax.npz"), np.load(f"{k}_damp.npz")
    xy = R["xy"]; fr = int(np.argmin(np.abs(R["t"] - tr))); fd = int(np.argmin(np.abs(M["t"] - td)))
    ur, ud, pr, pd = R["u"][fr], M["u"][fd], R["pe"][fr], M["pe"][fd]
    ax = fig.add_subplot(gs[r, 0])
    s = np.abs(xy[:, 1]) < 0.5; o = np.argsort(xy[s, 0])
    ax.axvspan(-400, 400, color="#f2f2f2", zorder=0)
    ax.plot(xy[s, 0][o], 100 * ur[s, 1][o], color=REL, lw=2, label="relaxation (slow, exact rest)")
    ax.plot(xy[s, 0][o], 100 * ud[s, 1][o], color=DMP, lw=2, ls=(0, (5, 2)), label="damping (default)")
    ax.set_xlim(-1500, 1500); ax.set_xlabel("x (m)"); ax.set_ylabel("ground moves up (cm)")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(f"{title}\nGround surface ({note})", loc="left")
    if r == 0: ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.text(0, ax.get_ylim()[0] + 0.03 * np.ptp(ax.get_ylim()), "tube below", ha="center", color=MUTE, fontsize=8.5)
    ax = fig.add_subplot(gs[r, 1])
    win = (np.abs(xy[:, 0]) < 700) & (xy[:, 1] > -D - 120)
    a, b = pr > 1e-4, pd > 1e-4
    ax.scatter(xy[win, 0], xy[win, 1], s=0.8, c="#d9d9d9", lw=0)
    for m, c, lab in ((win & a & b, BOTH, "yielded in both"), (win & a & ~b, REL, "relaxation only"),
                      (win & ~a & b, DMP, "damping only")):
        ax.scatter(xy[m, 0], xy[m, 1], s=7, c=c, lw=0, label=f"{lab} ({m.sum()})")
    ax.set_xlim(-700, 700); ax.set_ylim(-D - 120, 5); ax.set_aspect(1.6)
    ax.set_xlabel("x (m)"); ax.set_ylabel("depth y (m)")
    crown = int(np.argmin(np.hypot(xy[:, 0], xy[:, 1] + D - 9.85)))
    ax.set_title(f"Yielded rock (plastic strain > 1e-4)   crown moves up: relaxation {100*ur[crown,1]:.1f} cm, "
                 f"damping {100*ud[crown,1]:.1f} cm", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="lower left", fontsize=8.5, markerscale=1.6)
fig.suptitle("Same release step solved two ways: slow relaxation (true rest) vs damping shortcut.  Results as of 2026-12-06 12:00",
             x=0.01, ha="left", fontsize=12.5)
fig.text(0.01, 0.06, "Each row is one stuck release step from the 2026-11-27 chains (the round right after the first spall). Grey dots: mesh nodes; "
         "the empty region is the tube. Vertical scale exaggerated 1.6x.\nRow A compares relaxation at 91.5 % release with the damped frame at 90.7 %. "
         "Runs on buildhost: issue023_relaxation/cases (relaxation, 2026-12-04/06), issue025_stabilize/runs/*_default (damping, 2026-12-03).",
         fontsize=8.5, color="#666666")
fig.savefig("023-relax-vs-damping-ABC.png", dpi=100, bbox_inches="tight")
