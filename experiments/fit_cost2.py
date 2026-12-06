"""成本模型重拟合 (块粒度搬运版)。

与 fit_cost.py 的区别:
  1. 数据换成 GIDX=isel (块粒度 index_select) 的测量点;
  2. 估计量换成最小化**相对**误差的 IRLS (OLS 会被 per 臂的大数值主导,
     让 union 臂的 MAPE 高到 30%+), 并对同一套项在旧 (tok) 数据上重跑,
     使新旧系数可比。

模型:  t = a0 + a_mem*(1+2*mat)*beta/BW + a_comp*phi/PI + a_ker*L*B_eff
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import json, glob, sys, numpy as np

BW, PI = 1.4424e12, 372.3e12
L, HKV, HQ, DH, BLK = 36, 8, 32, 128, 64
R = f'{DATA}/runs/'
OUT = f'{DATA}/results/fit_cost2.json'
SETS = {'isel': ['_fit2', '_iso2_isel', '_gidx_isel'],
        'tok':  ['', '_iso_B1', '_iso_B2', '_iso_B4', '_iso_B8', '_iso_B16',
                 '_gidx_tok', '_b64']}


def load(tags):
    rows = []
    for t in tags:
        for f in sorted(glob.glob(R + 'bench_e2e_P*%s.json' % t)):
            if t == '' and any(x in f for x in ('_32b', '_cap', '_iso', '_rs', '_b64',
                                               '_fit2', '_gidx', '_L_')):
                continue
            d = json.load(open(f))
            for name, r in d['arms'].items():
                arm, B = name.rsplit('_B', 1); B = int(B)
                if arm == 'none' or r.get('attn_net_ms', 0) <= 0:
                    continue
                nbp, U = d['P'] // BLK, r['U']
                if arm == 'dense':
                    nread, nflop, beff, mat = nbp, B * nbp, 1, 0
                elif arm == 'per':
                    nread, nflop, beff, mat = B * d['k'], B * d['k'], B, 1
                else:
                    nread, nflop, beff, mat = U, B * U, 1, 1
                beta = 2 * nread * BLK * DH * HKV * L * 2
                phi = 2 * 2 * HQ * (nflop * BLK) * DH * L
                rows.append(dict(arm=arm, B=B, P=d['P'],
                                 x_mem=(1 + 2 * mat) * beta / BW,
                                 x_comp=phi / PI, x_ker=L * beff,
                                 t=r['attn_net_ms'] * 1e-3))
    return rows


def fit(rows, name):
    n = len(rows)
    X = np.stack([np.ones(n)] + [np.array([r[c] for r in rows])
                                 for c in ('x_mem', 'x_comp', 'x_ker')], 1)
    t = np.array([r['t'] for r in rows])
    pm = np.random.default_rng(0).permutation(n)
    tr, te = pm[:int(n * .75)], pm[int(n * .75):]
    c, *_ = np.linalg.lstsq(X[tr], t[tr], rcond=None); p = X @ c
    for _ in range(80):                                     # IRLS: 相对误差
        w = 1 / np.maximum(p, 1e-4)
        c, *_ = np.linalg.lstsq(X[tr] * w[tr, None], (t * w)[tr], rcond=None)
        p = X @ c
    r2 = 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    per = {a: float(np.abs(p[m] / t[m] - 1).mean())
           for a in ('dense', 'per', 'union')
           for m in [np.array([r['arm'] == a for r in rows])]}
    o = dict(set=name, n=n, a0_ms=c[0] * 1e3, a_mem=c[1], a_comp=c[2],
             a_ker_us=c[3] * 1e6, r2=r2,
             mape=float(np.abs(p / t - 1).mean()),
             mape_held=float(np.abs(p[te] / t[te] - 1).mean()), per_arm=per)
    print(f"[{name}] n={n}  a0={o['a0_ms']:.2f} ms  a_mem={c[1]:.3f}  "
          f"a_comp={c[2]:.3f}  a_ker={o['a_ker_us']:.1f} us")
    print(f"   R2={r2:.3f}  MAPE={o['mape']*100:.1f}%  held={o['mape_held']*100:.1f}%  "
          + "  ".join(f"{k}={v*100:.0f}%" for k, v in per.items()))
    # gather-free 上界: 3beta -> beta, 并去掉逐请求核开销
    sp = []
    for r, pi in zip(rows, p):
        if r['arm'] == 'dense':
            continue
        x2 = c[0] + c[1] * r['x_mem'] / 3 + c[2] * r['x_comp'] + c[3] * L
        sp.append(pi / x2)
    o['gatherfree_upper'] = float(np.mean(sp))
    print(f"   gather-free 上界 (稀疏两臂): {np.mean(sp):.2f}x "
          f"(范围 {min(sp):.2f}-{max(sp):.2f})")
    return o


res = [fit(load(v), k) for k, v in SETS.items()]
json.dump(res, open(OUT, 'w'), indent=1)
