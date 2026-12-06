# UASA: Union-Aware Sparse Attention for Shared-Prefix LLM Serving

Code for the paper

> **UASA: Union-Aware Sparse Attention for Shared-Prefix LLM Serving.**
> Ruijie Zhao, Xiaofei Yue, Fulun Ye, Fangming Zhao, Zhipeng Liu, Sheng Sun,
> Min Liu and Ziming Zhao. Submitted to *IEEE Transactions on Parallel and
> Distributed Systems*.

## The idea

When `B` requests share a prefix, each one independently picks its own top-`k`
KV blocks, but those choices overlap heavily. Their union grows as `ρ(B)·k`
with `ρ(16) ≈ 1.3–1.7`, not as `B·k`. UASA reads that union once per batch,
lets every request attend to all of it for free, resizes it to a schedulable
per-batch budget `C`, and maintains it incrementally with reference counts.

On Qwen3-8B and one Ascend 950PR die at 15K–128K context, UASA reads **12×
fewer prefix bytes per request** than per-request selection at equal or better
accuracy, and decodes up to **3.1×** and **1.20×** faster than per-request
selection and dense shared attention at `B = 16`.

The six schemes compared throughout are `Uasa`, `Dense-Shared` (one dense pass
over the prefix per batch, Hydragen / cascade-inference style), `PerReq-Sparse`
(Quest / NSA style), `Uasa-Union`, `Uasa-C` and `No-Prefix` (the non-attention
floor). All six live in `experiments/shared_acc.py` (accuracy) and
`experiments/bench_e2e_pa.py` (decode time).

## Layout

```
experiments/   the 27 experiment scripts, flat (they import each other as
               siblings, so they must stay in one directory)
scripts/       run_*.sh drivers that sweep P, B, k and C
figures/       mkfigs.py, the data behind the 7 data figures (figures/data)
               and the TikZ sources of the 7 schematics (figures/tikz)
data/results/  the fitted cost-model coefficients (Eq. 3), which the
               extrapolation and the simulator read
```

[`MAPPING.md`](MAPPING.md) lists every table and figure in the paper next to
the script that produced it.

This repository carries the code, the figure data and the cost-model fit, not
the raw run output. Scripts write their own JSON and logs under `data/`, which
is git-ignored.

## Running it

Python 3.10.

```bash
pip install -r requirements.txt
```

All 15 figures in the paper rebuild from the shipped figure data, with no NPU
and no model weights:

```bash
python figures/mkfigs.py        # -> figures/out/*.pdf
```

Two scripts run on the cost-model fit alone:

```bash
python experiments/project_hw.py   # §VI: Eq. (3) on 950PR / 950DT / H100
python experiments/sim_serve.py    # Table 10: trace-driven group throughput
```

Everything else loads a model or times a kernel, and needs an Ascend NPU with
CANN and `torch_npu` (install the wheel matching your CANN version). One die
per run, selected with `ASCEND_RT_VISIBLE_DEVICES` and `DEV`. Two environment
variables decide where things live:

| Variable      | Default    | Holds                                      |
|---------------|------------|--------------------------------------------|
| `UASA_DATA`   | `./data`   | `results/`, `runs/`, `logs/` written by runs |
| `UASA_ASSETS` | `./assets` | `models/`, `datasets/`, `tmp/`             |

Weights and datasets are not in this repository. Put them under
`$UASA_ASSETS`:

```
$UASA_ASSETS/models/{Qwen3-8B,Qwen3-32B,Mistral-7B-Instruct-v0.3,Yi-1.5-9B-Chat-16K}
$UASA_ASSETS/datasets/{ruler,LongBench,LongBench-v2,InfiniteBench}
$UASA_ASSETS/tmp/mooncake/            # the Mooncake FAST'25 trace, for trace_cdf.py
```

`experiments/dl_hf.py` and `experiments/dl_ms.py` fetch weights from a
HuggingFace mirror and from ModelScope.

A typical sweep, from the repository root:

```bash
bash scripts/run_sweep_docs.sh      # accuracy of all six schemes over documents
bash scripts/run_pa.sh              # decode time, materializing vs gather-free
bash scripts/run_brk.sh             # decode-step anatomy
```

## Notes

- Comments and docstrings inside the scripts are in Chinese. `README.md` and
  `MAPPING.md` are the English entry points.
- The numbers in the paper were measured on one Ascend 950PR die. Re-running
  the timings on different silicon will move them.

## License

MIT, see [LICENSE](LICENSE).
