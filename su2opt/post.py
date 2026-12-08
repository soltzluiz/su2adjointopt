"""Pos-processamento: Cp em secoes y = eta*b de designs ja avaliados (le os arquivos; nao roda o SU2).

Corte plano exato nas arestas da malha de superficie (tri/quad das paredes) + interpolacao linear.
Cp das variaveis conservativas do surface_flow.csv; confere o Cp de estagnacao antes de seguir.
Saidas em <work>/post/: cp_summary.txt, cp_compare.png, cp_<design>_eta<..>.csv
"""
import json
import os

import numpy as np

from . import ffd

ETAS = (0.20, 0.44, 0.65, 0.80, 0.90, 0.95)  # estacoes experimentais classicas da M6


def freestream(cfg):
    g = float(cfg.get("GAMMA_VALUE", 1.4))
    M = float(cfg["MACH_NUMBER"])
    ref = cfg.get("REF_DIMENSIONALIZATION", "DIMENSIONAL").upper()
    if ref != "FREESTREAM_VEL_EQ_MACH":
        raise SystemExit(f"REF_DIMENSIONALIZATION={ref} nao suportado (so FREESTREAM_VEL_EQ_MACH)")
    return g, M, 1.0 / g, 0.5 * M**2  # gamma, Mach, p_inf, q_inf (rho_inf=1, V_inf=M)


def surface_cp(dsn_dir, case, mesh_path):
    s = np.genfromtxt(os.path.join(dsn_dir, "direct", "surface_flow.csv"), delimiter=",", names=True)
    g, M, pinf, qinf = freestream(case.cfg)
    rho, E = s["Density"], s["Energy"]
    m2 = s["Momentum_x"]**2 + s["Momentum_y"]**2 + s["Momentum_z"]**2
    cp = ((g - 1) * (E - 0.5 * m2 / rho) - pinf) / qinf
    cp0 = 2 / (g * M**2) * ((1 + (g - 1) / 2 * M**2)**(g / (g - 1)) - 1)
    if abs(cp.max() - cp0) > 0.05 * cp0:
        raise SystemExit(f"{dsn_dir}: Cp max {cp.max():.3f} x estagnacao {cp0:.3f}: formula/adimensionalizacao errada")
    mesh = ffd.read_su2(mesh_path)
    ids = s["PointID"].astype(int)
    xyz = mesh["xyz"][ids]
    if np.abs(xyz - np.c_[s["x"], s["y"], s["z"]]).max() > 1e-8:
        raise SystemExit(f"{dsn_dir}: PointID nao bate com a malha {mesh_path}")
    node_cp = np.full(len(mesh["xyz"]), np.nan)
    node_cp[ids] = cp
    els = [e for m in case.markers for e in mesh["markers"][m]]
    return mesh["xyz"], node_cp, els


def section(xyz, cp, els, y0):
    """Intersecao do plano y=y0 com as arestas dos elementos -> pontos (x, z, Cp) unicos."""
    pts = {}
    for e in els:
        for a, b in zip(e, list(e[1:]) + [e[0]]):
            ya, yb = xyz[a, 1] - y0, xyz[b, 1] - y0
            if ya * yb < 0 or (ya == 0 and yb != 0):
                t = ya / (ya - yb)
                x, z = xyz[a, [0, 2]] + t * (xyz[b, [0, 2]] - xyz[a, [0, 2]])
                pts[(round(x, 7), round(z, 7))] = cp[a] + t * (cp[b] - cp[a])
    p = np.array([(x, z, c) for (x, z), c in pts.items()])
    le, te = p[p[:, 0].argmin()], p[p[:, 0].argmax()]
    chord = te[0] - le[0]
    zline = le[1] + (p[:, 0] - le[0]) / chord * (te[1] - le[1])
    up = p[p[:, 1] >= zline]
    lo = p[p[:, 1] < zline]
    xc = lambda q: (q[q[:, 0].argsort(), 0] - le[0]) / chord
    return xc(up), up[up[:, 0].argsort(), 2], xc(lo), lo[lo[:, 0].argsort(), 2]


def shock(xc, cp, w=0.10, start=0.17):
    """Maior recompressao no extradorso: max de Cp(x+w/2)-Cp(x-w/2) para x/c em [start, 0.9].
    Malha grossa espalha o choque em ~0.1c, entao 'salto' = recompressao numa janela w (nao e salto de Rankine-Hugoniot)."""
    x = np.linspace(start, 0.9, 161)
    d = np.interp(x + w / 2, xc, cp) - np.interp(x - w / 2, xc, cp)
    return x[d.argmax()], d.max()


def pipe_mesh(c, dd):
    """Malha deformada do design na pasta dd (modo fila: ao lado da baseline; local: dd/deform/mesh_def.su2)."""
    if c.morph_dir:
        stem = os.path.splitext(os.path.basename(c.mesh))[0]
        return os.path.join(c.morph_dir, f"{stem}_{os.path.basename(dd).replace('dsn_', '')}.su2")
    return os.path.join(dd, "deform", "mesh_def.su2")


def cp_compare(c, dsns):
    """dsns: hashes (ou pastas) de designs; o primeiro e a referencia."""
    out_dir = c.posproc
    os.makedirs(out_dir, exist_ok=True)
    data = {}
    for d in dsns:
        dd = d if os.path.isdir(d) else os.path.join(c.work, f"dsn_{d}")
        mesh = pipe_mesh(c, dd)
        J = json.load(open(os.path.join(dd, "result.json")))
        dv = np.loadtxt(os.path.join(dd, "dv.dat"))
        name = ("baseline" if not np.any(dv) else os.path.basename(dd).replace("dsn_", "")) + f" CD={J['CD']:.5f}"
        data[name] = surface_cp(dd, c, mesh if os.path.exists(mesh) else c.mesh_ffd)
    b = max(x[np.unique(np.concatenate(e)), 1].max() for x, _, e in data.values())  # envergadura = max y da parede
    lines = [f"{'eta':>5} {'design':>24} {'Cp_min_ext':>11} {'x/c recomp':>11} {'dCp/0.1c':>9}"]
    secs = {}
    for eta in ETAS:
        for name, (xyz, cp, els) in data.items():
            s = section(xyz, cp, els, eta * b)
            secs[(eta, name)] = s
            xs, jump = shock(s[0], s[1])
            lines.append(f"{eta:5.2f} {name:>24} {s[1].min():11.3f} {xs:11.3f} {jump:9.3f}")
            np.savetxt(os.path.join(out_dir, f"cp_{name.split()[0]}_eta{eta:.2f}.csv"),
                       np.r_[np.c_[s[0], s[1], np.ones_like(s[0])], np.c_[s[2], s[3], np.zeros_like(s[2])]],
                       delimiter=",", header="x_c,cp,extradorso", comments="")
    txt = "\n".join(lines)
    open(os.path.join(out_dir, "cp_summary.txt"), "w").write(txt + "\n")
    print(txt)
    plot(secs, list(data), os.path.join(out_dir, "cp_compare.png"))


def plot(secs, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # ordem categorica fixa (dataviz)
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.8), sharex=True, sharey=True)
    for ax, eta in zip(axs.flat, ETAS):
        for n, col in zip(names, colors):
            xu, cu, xl, cl = secs[(eta, n)]
            ax.plot(xu, -cu, color=col, lw=2, label=n)
            ax.plot(xl, -cl, color=col, lw=2, ls="--")
        ax.set_title(f"η = {eta:.2f}", fontsize=10, color="#191919")
        ax.grid(color="#e6e6e6", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#999999")
        ax.tick_params(colors="#666666", labelsize=8)
    for ax in axs[1]:
        ax.set_xlabel("x/c", color="#666666")
    for ax in axs[:, 0]:
        ax.set_ylabel("−Cp", color="#666666")
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, [f"{x}" for x in l], loc="upper center", ncol=len(names), frameon=False,
               title="design (linha cheia: extradorso; tracejada: intradorso)", title_fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    print(f"figura: {path}")



def yplus(case, pipe, dsn):
    """y+ por parede no design dsn (padrao: baseline), do surface_flow.csv do primal. Exige VOLUME_OUTPUT com
    PRIMITIVE no solver.cfg (o SU2 so grava Y_Plus nesse grupo). Criterio usual para SA sem lei de parede: y+ <= 1."""
    path = os.path.join(case.work, f"dsn_{dsn}", "direct", "surface_flow.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} nao existe: rode 'eval' antes")
    head = [h.strip().strip('"') for h in open(path).readline().split(",")]
    if "Y_Plus" not in head:
        raise SystemExit("surface_flow.csv sem Y_Plus: ponha VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE) no "
                         "solver.cfg e rode 'clean' + 'eval'")
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(head.index("PointID"), head.index("Y_Plus")), ndmin=2)
    yp = dict(zip(a[:, 0].astype(int), a[:, 1]))
    m = pipe.mesh
    walls = [k for k in m["markers"] if k in (case.boundaries or {}).get("walls", case.markers)]
    print(f"{'parede':<24}{'nos':>9}{'media':>9}{'p95':>9}{'max':>9}{'% > 1':>8}")
    for k in walls:
        v = np.array([yp[n] for n in np.unique(ffd.flat(m["markers"][k])) if n in yp])
        if len(v):
            print(f"{k:<24}{len(v):>9}{v.mean():>9.3f}{np.percentile(v, 95):>9.3f}{v.max():>9.3f}"
                  f"{100 * (v > 1).mean():>7.1f}%")
