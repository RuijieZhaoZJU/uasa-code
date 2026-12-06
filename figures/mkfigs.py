"""Regenerate the data figures of the UASA paper.

Usage:  python3 figures/mkfigs.py           (run from the repository root)
Writes figures/out/<name>.pdf, the files main.tex includes as figs/<name>.pdf.
Multi-panel figures are written as one PDF per panel (<name>_a.pdf,
<name>_b.pdf) plus a shared legend strip (<name>_legend.pdf), assembled in
main.tex with subcaption's subfigure environment.
The seven schematics (teaser, coretail, overview, expand, resize, paths,
refcount) are TikZ sources in figures/tikz/ that share tikz/uasa-style.tex.

Data sources
  rho     : Table "rho" in main.tex (Quest selector), hard-coded below;
            same numbers exported to figures/data/rho.csv
  trace   : figures/data/trace.csv
  tput    : figures/data/tput.csv
  overlap : figures/data/overlap.json
  pareto  : figures/data/pareto.csv
  anatomy : Table "brk" in main.tex (P=128K, B=16); the r=4 row amortizes the
            selection and copy stages over four steps; hard-coded below,
            same numbers exported to figures/data/anatomy.csv

Style
  * Single-panel figures are one compsoc column wide (3.5 in) and FIG_H tall,
    panels are PANEL_W x PANEL_H and legend strips COL x LEG_H. All are saved
    without a tight bounding box at the size at which main.tex places them,
    so all text prints at its true size (7--8 pt).
  * Times-style serif text and math (STIX, embedded as TrueType), matching the
    body text and the Times (mathptmx) TikZ schematics in figures/tikz/.
  * One colour and one marker per scheme in every figure, shared with
    figures/tikz/*.tex, and legends in the same scheme order everywhere.
  * Office-theme colours (figures/tikz/uasa-style.tex uses the same hex values),
    boxed axes with inward ticks and black edges on bars.
  * Panel titles are set by \\subcaption in main.tex and shared legends sit
    above the panels.
"""
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.environ.get("UASA_FIGS", os.path.join(HERE, "out"))
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

COL = 3.5      # compsoc column width (252.9 pt)
FIG_H = 1.8    # height of every single-panel column figure (in)
PANEL_W = 1.70 # one subfigure panel, placed at 0.485\columnwidth (in)
PANEL_H = 1.50 # uniform panel height (in)
LEG_H = 0.20   # shared legend strip above a pair of panels (in)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Liberation Serif", "Times New Roman",
                   "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "text.color": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.0,
    "axes.labelpad": 2,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.5,
    "grid.linestyle": (0, (3, 2)),
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.0,
    "legend.borderaxespad": 0.2,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.6,
    "hatch.linewidth": 0.5,
    "patch.linewidth": 0.5,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

# scheme identities: Office-theme colours, shared with figures/tikz/uasa-style.tex
UASA, UASA_L = "#4472c4", "#deebf7"
PERREQ, PERREQ_L = "#ed7d31", "#fbe5d6"
UASAC = "#70ad47"
DENSE = "#7f7f7f"
GOLD, BLUE_T, GRAY_T = "#ffd966", "#9dc3e6", "#d9d9d9"
INK, INK2 = "#000000", "#404040"
RAMP4 = ["#bdd7ee", "#9dc3e6", "#5b9bd5", "#2e75b6"]   # ordered: light -> dark
EDGE = dict(ec="black", lw=0.5)

SCHEME = {   # name -> (colour, marker, marker size)
    "Dense-Shared": (DENSE, "*", 5.5),
    "PerReq-Sparse": (PERREQ, "s", 3.2),
    "UASA-Union": (UASA, "o", 3.4),
    "UASA-C": (UASAC, "^", 3.6),
}


def new_fig(ncols=1, **gs):
    fig = plt.figure(figsize=(COL, FIG_H), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.0)
    axes = fig.subplots(1, ncols, gridspec_kw=gs or None)
    return fig, axes


def new_panel(rect=(0.235, 0.215, 0.725, 0.75)):
    """One subfigure panel with a fixed axes rectangle, so that paired panels
    align exactly when placed side by side."""
    fig = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig.add_axes(rect)
    return fig, ax


def legend_strip(handles, name, ncol, **kw):
    fig = plt.figure(figsize=(COL, LEG_H))
    fig.legend(handles=handles, loc="center", ncol=ncol, **kw)
    save(fig, name)


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))   # exact size, no tight bbox
    plt.close(fig)


def read_rows(path):
    with open(path) as f:
        return [r for r in f.read().splitlines() if r and not r.startswith("#")]


def scheme_handle(name, label=None, ls="-"):
    c, m, ms = SCHEME[name]
    return Line2D([], [], color=c, marker=m, ms=ms, lw=1.3, ls=ls,
                  label=label or name)


# ---------------------------------------------------------------- rho
RHO = {  # P -> (k, k/N_B, rho(2), rho(4), rho(8), rho(16), c)   [Table "rho"]
    "15K":  [(16, .07, 1.027, 1.158, 1.277, 1.385, .096),
             (32, .14, 1.112, 1.248, 1.374, 1.497, .124),
             (64, .27, 1.146, 1.295, 1.432, 1.555, .139),
             (128, .54, 1.115, 1.213, 1.283, 1.339, .085)],
    "30K":  [(64, .14, 1.131, 1.250, 1.379, 1.500, .125),
             (128, .27, 1.147, 1.284, 1.400, 1.516, .129),
             (256, .54, 1.119, 1.204, 1.271, 1.320, .080)],
    "60K":  [(128, .14, 1.174, 1.332, 1.488, 1.653, .163),
             (256, .27, 1.162, 1.309, 1.445, 1.574, .144),
             (384, .41, 1.151, 1.265, 1.364, 1.449, .112),
             (512, .54, 1.117, 1.199, 1.265, 1.315, .079)],
    "120K": [(256, .14, 1.185, 1.332, 1.495, 1.653, .163),
             (512, .27, 1.177, 1.324, 1.464, 1.588, .147),
             (768, .41, 1.161, 1.274, 1.369, 1.452, .113),
             (1024, .54, 1.126, 1.211, 1.282, 1.331, .083)],
}


def fig_rho():
    # (a) blocks read per batch against B at k/N_B = 0.27
    fig, a = new_panel()
    Bs = [1, 2, 4, 8, 16]
    a.plot(Bs, Bs, color=PERREQ, marker="s", ms=3.2, zorder=3)
    for P, rows in RHO.items():   # the four prefix lengths nearly coincide
        r = [x for x in rows if abs(x[1] - .27) < 1e-6][0]
        a.plot(Bs, [1.0] + list(r[2:6]), color=UASA, marker="o", ms=2.8,
               lw=1.0, zorder=4)
    a.annotate("", xy=(16, 1.95), xytext=(16, 15.4),
               arrowprops=dict(arrowstyle="<|-|>", lw=0.7, color=INK,
                               mutation_scale=6, shrinkA=0, shrinkB=0))
    a.text(14.4, 5.0, "10$\\times$\nfewer", ha="right", va="center",
           fontsize=7.5, linespacing=1.05)
    a.set_xscale("log", base=2)
    a.set_xticks(Bs, [str(x) for x in Bs])
    a.minorticks_off()
    a.set_xlim(0.85, 19)
    a.set_ylim(0, 17)
    a.set_yticks([0, 4, 8, 12, 16])
    a.set_xlabel("group size $B$")
    a.set_ylabel("blocks per batch ($\\times k$)")
    save(fig, "rho_a")

    # (b) heatmap of the slope c over prefix length and budget fraction
    fracs = [.07, .14, .27, .41, .54]
    Ps = list(RHO)
    grid = [[None] * len(fracs) for _ in Ps]
    for i, P in enumerate(Ps):
        for r in RHO[P]:
            grid[i][fracs.index(r[1])] = r[6]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", ["#f4f8fc"] + RAMP4)
    lo, hi = 0.07, 0.17
    fig, b = new_panel((0.255, 0.215, 0.70, 0.75))
    b.grid(False)
    b.tick_params(top=False, right=False)
    for i, P in enumerate(Ps):
        for j, v in enumerate(grid[i]):
            y = len(Ps) - 1 - i
            if v is None:
                b.add_patch(Rectangle((j - .5, y - .5), 1, 1, fc="white",
                                      ec="#bfbfbf", lw=0.5, hatch="////"))
                continue
            t = (v - lo) / (hi - lo)
            b.add_patch(Rectangle((j - .5, y - .5), 1, 1, fc=cmap(t),
                                  ec="black", lw=0.5))
            b.text(j, y, f"{v:.3f}"[1:], ha="center", va="center",
                   fontsize=7, color="white" if t > 0.72 else INK)
    b.set_xlim(-.5, len(fracs) - .5)
    b.set_ylim(-.5, len(Ps) - .5)
    b.set_xticks(range(len(fracs)), [f"{f:.2f}"[1:] for f in fracs])
    b.set_yticks(range(len(Ps)), Ps[::-1])
    b.tick_params(length=0)
    b.set_xlabel(r"budget fraction $k/N_B$")
    b.set_ylabel("prefix length $P$")
    save(fig, "rho_b")

    h = [Line2D([], [], color=PERREQ, marker="s", ms=3.2, lw=1.2,
                label="per request, $Bk$"),
         Line2D([], [], color=UASA, marker="o", ms=3.0, lw=1.2,
                label="union $\\rho(B)k$, $P$ = 15K\u2013120K")]
    legend_strip(h, "rho_legend", 2, handlelength=1.8, columnspacing=1.6)


# ---------------------------------------------------------------- trace
def fig_trace():
    lines = read_rows(os.path.join(DATA, "trace.csv"))
    summ = {}
    for l in lines[1:]:
        p = l.split(",")
        if p[0] == "threshold_tokens":
            break
        summ[int(p[0])] = float(p[3])
    ccdf = {}
    for l in lines:
        p = l.split(",")
        if len(p) == 4 and p[0].isdigit():
            ccdf.setdefault(int(p[0]), {})[int(p[1])] = float(p[3])
    cats = [(1, r"$\geq$2"), (2, r"$\geq$3"), (4, r"$\geq$5"), (8, r"$\geq$9")]
    fig, ax = new_fig(1)
    th = sorted(ccdf)
    wbar = 0.19
    for t, (T, col) in enumerate(zip(th, RAMP4)):
        xs = [i + (t - 1.5) * wbar for i in range(len(cats))]
        vals = [ccdf[T][x] for x, _ in cats]
        ax.bar(xs, vals, width=wbar, color=col, zorder=3, **EDGE,
               label=rf"$\geq${T // 1024}K shared (mean $B$ = {summ[T]:.1f})")
        if T == th[-1]:
            for x, v in zip(xs, vals):
                if v > 0:
                    ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=7)
    ax.text(3, 0.03, "no group\nexceeds 8", ha="center", va="bottom",
            fontsize=7, color=INK2, linespacing=1.0)
    ax.set_xticks(range(len(cats)), [c for _, c in cats])
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.set_xlabel("peak concurrent group size $B$")
    ax.set_ylabel("share of requests")
    ax.set_ylim(0, 0.86)
    ax.set_yticks([0, .2, .4, .6, .8])
    ax.set_xlim(-0.55, 3.55)
    fig.legend(loc="outside upper center", ncol=2, title=None,
               handlelength=1.2, columnspacing=1.0, labelspacing=0.25)
    save(fig, "trace")


# ---------------------------------------------------------------- pareto
def fig_pareto():
    rows = list(csv.DictReader(read_rows(os.path.join(DATA, "pareto.csv"))))
    arms = {"Dense-Shared": "Dense-Shared", "PerReq-Sparse": "PerReq-Sparse",
            "Uasa-Union": "UASA-Union", "Uasa-C": "UASA-C"}
    annot = {"30K": (259, 21.53, 0.90), "120K": (1027, 85.74, 0.70)}
    xlim = {"30K": (3, 400), "120K": (12, 1600)}
    for P, tag in zip(["30K", "120K"], "ab"):
        fig, ax = new_panel()
        ax.grid(True, axis="both")
        for arm, name in arms.items():
            pts = sorted((float(r["blocks_per_request"]), float(r["accuracy"]))
                         for r in rows if r["P"] == P and r["arm"] == arm)
            c, m, ms = SCHEME[name]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, marker=m,
                    ls="none" if name == "Dense-Shared" else "-",
                    ms=ms + (2.2 if name == "Dense-Shared" else 0.2),
                    clip_on=False, zorder=4)
        x1, x0, y = annot[P]
        ax.annotate("", xy=(x0 * 1.18, y), xytext=(x1 / 1.18, y),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK,
                                    mutation_scale=7))
        above = P == "120K"
        ax.text(math.sqrt(x0 * x1), y + (0.03 if above else -0.035),
                "12$\\times$ fewer\nbytes", ha="center",
                va="bottom" if above else "top", fontsize=7.5,
                linespacing=1.0)
        ax.set_xscale("log")
        ax.set_ylim(0.1, 1.05)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlim(*xlim[P])
        ax.set_xlabel("blocks read per request")
        ax.set_ylabel("needle accuracy")
        save(fig, f"pareto_{tag}")
    h = [scheme_handle(n) for n in ["Dense-Shared", "PerReq-Sparse",
                                    "UASA-Union", "UASA-C"]]
    h[0] = Line2D([], [], color=DENSE, marker="*", ms=6.5, ls="none",
                  label="Dense-Shared")
    legend_strip(h, "pareto_legend", 4, handlelength=1.6, columnspacing=1.0)


# ---------------------------------------------------------------- anatomy
def fig_anatomy():
    # Table "brk", P=128K, B=16 (ms per decode step, summed over 36 layers)
    digest, topk, dedup = 2.35, 0.45, 2.18
    mat_u, attn_u = 18.24, 12.88
    mat_p, attn_p = 196.4, 96.8
    attn_d = 18.90
    suf_merge = 1.16 + 3.34
    rows = [
        ("Dense-Shared", [("attn", attn_d), ("rest", suf_merge)]),
        ("PerReq-Sparse", [("sel", digest + topk), ("copy", mat_p),
                           ("attn", attn_p), ("rest", suf_merge)]),
        ("UASA, $r$ = 1",
         [("sel", digest + topk + dedup), ("copy", mat_u), ("attn", attn_u),
          ("rest", suf_merge)]),
        ("UASA, $r$ = 4",
         [("sel", (digest + topk + dedup) / 4), ("copy", mat_u / 4),
          ("attn", attn_u), ("rest", suf_merge)]),
    ]
    sty = {"sel": ("selection", GOLD, None),
           "copy": ("copy (materialize)", "#f4b183", "//////"),
           "attn": ("prefix attention", BLUE_T, None),
           "rest": ("suffix + merge", GRAY_T, None)}
    XMAX = 50
    fig, ax = new_fig(1)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    for i, (name, segs) in enumerate(rows):
        y = len(rows) - 1 - i
        left = 0.0
        for key, v in segs:
            lab, c, hatch = sty[key]
            w = min(v, max(0.0, XMAX - left))
            if w > 0:
                ax.barh(y, w, left=left, height=0.62, color=c, hatch=hatch,
                        zorder=3, **EDGE)
                if w >= 7 and key in ("copy", "attn"):
                    txt = (f"{v:.1f}" if v < 100 else
                           f"{v:.0f} ms: $B$ private copies")
                    ax.text(left + w / 2, y, txt, ha="center", va="center",
                            fontsize=7, zorder=4,
                            bbox=dict(boxstyle="square,pad=0.12", fc=c,
                                      ec="none") if hatch else None)
            left += v
        total = sum(v for _, v in segs)
        if total > XMAX:
            ax.text(XMAX + 0.8, y, f"{total:.0f} ms", va="center", ha="left",
                    fontsize=7.5)
            ax.plot([XMAX - 1.1, XMAX - 0.1], [y - 0.38, y + 0.38],
                    color="white", lw=2.4, zorder=5, clip_on=False)
            ax.plot([XMAX - 1.6, XMAX - 0.6], [y - 0.38, y + 0.38],
                    color="black", lw=0.5, zorder=6, clip_on=False)
            ax.plot([XMAX - 0.6, XMAX + 0.4], [y - 0.38, y + 0.38],
                    color="black", lw=0.5, zorder=6, clip_on=False)
        else:
            ax.text(total + 0.8, y, f"{total:.1f} ms", va="center", ha="left",
                    fontsize=7.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.tick_params(axis="y", which="both", length=0, labelsize=7.5)
    ax.set_xlim(0, XMAX + 8)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel("time per decode step (ms) at $P$ = 128K, $B$ = 16")
    handles = [Patch(fc=c, hatch=h, label=lab, **EDGE)
               for lab, c, h in sty.values()]
    fig.legend(handles=handles, loc="outside upper center", ncol=4,
               handlelength=1.4, columnspacing=0.9)
    save(fig, "anatomy")


# ---------------------------------------------------------------- tput
def fig_tput():
    """Step time against B for the three arms on both execution paths."""
    rows = list(csv.DictReader(read_rows(os.path.join(DATA, "tput.csv"))))
    style = {"dense": "Dense-Shared", "per": "PerReq-Sparse",
             "union": "UASA-Union"}
    lab = {"32K": ((16, 15.2, 3.2, 95), ), "128K": ((6, 25.0, 3.2, 330), )}
    for P, tag in zip(["32K", "128K"], "ab"):
        fig, ax = new_panel((0.27, 0.215, 0.70, 0.75))
        ax.grid(True, axis="both")
        for arm in ("dense", "per", "union"):
            c, m, ms = SCHEME[style[arm]]
            for kern, ls, alpha in (("gather", (0, (3, 1.6)), 0.55),
                                    ("pa", "-", 1.0)):
                pts = sorted((int(r["B"]), float(r["ms_per_step"])) for r in rows
                             if r["P"] == P and r["arm"] == arm
                             and r["kern"] == kern)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c,
                        marker=m, ms=ms + (0.6 if arm == "dense" else 0),
                        lw=1.1, ls=ls, alpha=alpha,
                        zorder=4 if kern == "pa" else 3)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
        ax.minorticks_off()
        ax.set_xlim(0.8, 80)
        ax.set_ylim(9, 2600)
        ax.set_yticks([20, 50, 100, 300, 1000],
                      ["20", "50", "100", "300", "1000"])
        ax.set_xlabel("group size $B$")
        ax.set_ylabel("step time (ms)")
        (xu, yu, xp, yp), = lab[P]
        ax.text(xu, yu, "flat in $B$", color=UASA, fontsize=7.5,
                ha="center", va="top")
        ax.text(xp, yp, r"$\propto B$", color=PERREQ, fontsize=7.5,
                ha="center", va="bottom")
        save(fig, f"tput_{tag}")
    h = [scheme_handle("Dense-Shared"), scheme_handle("PerReq-Sparse"),
         scheme_handle("UASA-Union", "UASA"),
         Line2D([], [], color="#595959", lw=1.1, ls="-", label="gather-free"),
         Line2D([], [], color="#595959", lw=1.1, ls=(0, (3, 1.6)), alpha=0.6,
                label="materializing")]
    legend_strip(h, "tput_legend", 5, handlelength=1.15, columnspacing=0.55,
                 handletextpad=0.25, fontsize=7.2)


# ---------------------------------------------------------------- overlap
def fig_overlap():
    """Why 12x fewer requested bytes is not 12x less time once a cache helps."""
    d = json.load(open(os.path.join(DATA, "overlap.json")))
    per = [r for r in d["rows"] if r["shape"] == "per"]
    uni = [r for r in d["rows"] if r["shape"] == "union"]
    xs = [r["distinct"] for r in per]
    lab = lambda v: f"{v // 1024}K" if v >= 1024 else str(v)

    fig, a = new_panel()
    a.axvspan(300, 390, color=UASA_L, lw=0, zorder=0)
    a.text(345, 1.62, "working\npoint", ha="center", va="top", fontsize=7,
           color=INK2, linespacing=1.0)
    a.plot(xs, [r["ms"] for r in per], color=PERREQ, marker="s", ms=3.2,
           zorder=4)
    xu = [r["distinct"] for r in uni]
    a.plot(xu, [r["ms"] for r in uni], color=UASA, marker="o", ms=3.2, zorder=4)
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xticks(xs, [lab(x) for x in xs])
    a.minorticks_off()
    a.set_ylim(0.065, 1.8)
    a.set_yticks([0.1, 0.2, 0.5, 1.0], ["0.1", "0.2", "0.5", "1.0"])
    a.set_xlabel("distinct blocks")
    a.set_ylabel("kernel time (ms)")
    save(fig, "overlap_a")

    fig, b = new_panel()
    b.axvspan(300, 390, color=UASA_L, lw=0, zorder=0)
    bw = [r["req_GB"] / r["ms"] for r in per]      # GB/ms = TB/s
    b.plot(xs, bw, color=PERREQ, marker="s", ms=3.2, zorder=4)
    b.axhline(1.442, color=INK, lw=0.7, ls=(0, (1, 1.2)), zorder=3)
    b.text(xs[-1], 1.30, "HBM peak 1.44 TB/s", ha="right", va="top",
           fontsize=7)
    b.set_xscale("log", base=2)
    b.set_xticks(xs, [lab(x) for x in xs])
    b.minorticks_off()
    b.set_xlabel("distinct blocks")
    b.set_ylabel("requested TB/s")
    b.set_ylim(0, 3.2)
    b.set_yticks([0, 1, 2, 3])
    save(fig, "overlap_b")
    h = [Line2D([], [], color=PERREQ, marker="s", ms=3.2, lw=1.2,
                label="per-request pass ($Bk$ requested)"),
         Line2D([], [], color=UASA, marker="o", ms=3.2, lw=1.2,
                label="union pass ($C$ requested)")]
    legend_strip(h, "overlap_legend", 2, handlelength=1.8, columnspacing=1.4)


# ---------------------------------------------------------------- stats
STATS = {  # k -> [(B, delta, lo, hi)]   [Table S2, 23 documents, P = 15K]
    16: [(2, -.014, -.026, -.001), (4, -.008, -.021, .003),
         (8, -.007, -.017, .003), (16, -.003, -.016, .011)],
    32: [(2, .001, -.021, .024), (4, .015, -.012, .042),
         (8, .034, .003, .066), (16, .046, .014, .079)],
    64: [(2, .004, -.014, .022), (4, .027, .001, .053),
         (8, .039, .008, .071), (16, .071, .038, .103)],
}


def fig_stats():
    """Paired accuracy difference UASA-Union minus PerReq-Sparse with 95%
    bootstrap intervals over documents; filled markers exclude zero."""
    fig, ax = new_fig(1)
    ax.axhline(0, color=INK, lw=0.6, zorder=2)
    cols = {16: "#9dc3e6", 32: "#4472c4", 64: "#1f3864"}
    off = {16: -0.22, 32: 0.0, 64: 0.22}
    Bs = [2, 4, 8, 16]
    for k, rows in STATS.items():
        for B, dlt, lo, hi in rows:
            x = Bs.index(B) + off[k]
            sig = lo > 0 or hi < 0
            ax.plot([x, x], [100 * lo, 100 * hi], color=cols[k], lw=1.2,
                    solid_capstyle="butt", zorder=3)
            ax.plot(x, 100 * dlt, marker="o", ms=4.0, color=cols[k],
                    mfc=cols[k] if sig else "white", mew=1.0, zorder=4)
        xs = [Bs.index(B) + off[k] for B, *_ in rows]
        ax.plot(xs, [100 * r[1] for r in rows], color=cols[k], lw=0.6,
                alpha=0.6, zorder=2)
    ax.axhspan(-3.5, 0, color=PERREQ_L, lw=0, zorder=0)
    ax.text(3.45, -2.9, "per-request better", ha="right", va="bottom",
            fontsize=7)
    ax.text(-0.45, 9.6, "union better", ha="left", va="top", fontsize=7)
    ax.set_xticks(range(4), [str(b) for b in Bs])
    ax.tick_params(axis="x", which="both", top=False)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-3.5, 10.5)
    ax.set_yticks([-2, 0, 2, 4, 6, 8, 10])
    ax.set_xlabel("group size $B$")
    ax.set_ylabel(r"$\Delta$ accuracy (points)")
    h = [Line2D([], [], color=cols[k], marker="o", ms=4.0, lw=1.2,
                label=f"$k$ = {k}") for k in STATS]
    h += [Line2D([], [], color=INK2, marker="o", ms=4.0, mfc=INK2, ls="none",
                 label="CI excludes 0"),
          Line2D([], [], color=INK2, marker="o", ms=4.0, mfc="white",
                 ls="none", label="CI includes 0")]
    fig.legend(handles=h, loc="outside upper center", ncol=5,
               handlelength=1.3, columnspacing=0.8, handletextpad=0.3)
    save(fig, "stats")


if __name__ == "__main__":
    fig_rho()
    fig_trace()
    fig_pareto()
    fig_anatomy()
    fig_tput()
    fig_overlap()
    fig_stats()
    print("figures written to", OUT)
