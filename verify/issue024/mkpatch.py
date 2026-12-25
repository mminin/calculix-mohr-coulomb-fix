"""Write patches/<target>/0025-*.patch from scratch trees src.0023 (base) and src (patched)."""
import difflib
from pathlib import Path

W = Path(__file__).resolve().parents[1]
WT = Path(__file__).resolve().parents[2]
NAME = "0025-add-abaqus-mohr-coulomb-flow-potential.patch"
HEAD = """From 0000000000000000000000000000000000000000 Mon Sep 17 00:00:00 2001
From: Mikhail Minin <mminin2010@gmail.com>
Date: Thu, 3 Dec 2026 12:00:00 -0700
Subject: [PATCH] Add Abaqus's Mohr-Coulomb flow potential (*MOHR COULOMB,
 ECCENTRICITY / DEVIATORIC ECCENTRICITY)

With ECCENTRICITY=eps and/or DEVIATORIC ECCENTRICITY=e on the *MOHR COULOMB
card (Abaqus syntax and defaults: eps 0.1, e = (3 - sin phi)/(3 + sin phi),
1/2 < e <= 1), the material keeps the sharp Mohr-Coulomb yield surface but
flows by Abaqus's smooth potential (Abaqus Theory Guide 4.4.5):
  G = sqrt((eps c0 tan psi)^2 + (R_mw(Theta, e) q)^2) - p tan psi,
R_mw the Menetrey-Willam elliptic function scaled by R_mc(pi/3, phi), c0 the
cohesion at zero plastic strain. With the cut-off cap (CCX_MC_TCUT_RATIO /
CCX_MC_TCUT) the cap flows by Abaqus's Rankine potential
  G_t = sqrt((0.1 st0)^2 + (R_t(Theta, 0.6) q)^2) - p.
The potentials are convex and isotropic, so returns keep the principal order:
the yield functions are linear in the ordered principal stresses and no
corner or apex active sets are needed. Newton on stresses and multipliers for
{MC}, {cap}, {MC, cap}, with a bracketed multiplier-root fallback where the
full step overshoots near an edge; consistent non-symmetric tangent, and the
unsymmetric solver is used for these materials (deviatoric flow is always
non-associated). Cohesion tables use the cut-off law's cohesion search, also
without the cap. PEEQ keeps CalculiX's tensor-norm convention (Abaqus uses
plastic work / c). Rejected: HYPERBOLIC together with the eccentricities.

The eccentricities are stored in elcon(6) (eps; 0 = off) and elcon(7)
(e; 0 = default), ncmat_ >= 7. Without the parameters results are unchanged.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
---
"""
for t in ("master", "2.21"):
    base, new = W / t / "src.0023", W / t / "src"
    out = [HEAD]
    for f in sorted(p.name for p in new.iterdir() if p.is_file()):
        a, b = base / f, new / f
        if not a.exists() or a.read_bytes() == b.read_bytes():
            continue
        al = a.read_text(errors="surrogateescape").splitlines(keepends=True)
        bl = b.read_text(errors="surrogateescape").splitlines(keepends=True)
        out.append(f"diff --git a/src/{f} b/src/{f}\n")
        out.extend(difflib.unified_diff(al, bl, f"a/src/{f}", f"b/src/{f}", n=3))
    out.append("-- \n2.43.0\n\n")
    (WT / "patches" / t / NAME).write_text("".join(out), errors="surrogateescape")
    print(t, sum(1 for x in out if x.startswith("diff --git")), "files")
