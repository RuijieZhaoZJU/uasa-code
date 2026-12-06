# Paper float → script

Every table and figure in the paper next to the script that produced it.
Paths are relative to the repository root.

## Tables

| # | What it shows | Script |
|---|---------------|--------|
| 1 | Design space of shared-prefix and sparse decode attention | — (from the literature) |
| 2 | Union inflation ρ(B) of Quest's selector on Qwen3-8B, with the fit `ρ = 1 + c·log₂B` | `shared_needle.py` |
| 3 | ρ(B) on four models at k = 32 | `shared_needle_any.py` |
| 4 | Accuracy and prefix traffic of all six schemes at B = 16 | `shared_acc.py`, `acc_cap.py` |
| 5 | Decode performance at the budgets of Table 4 | `bench_e2e_pa.py` |
| 6 | Top-1 agreement with the dense decode at B = 16 | `fidelity.py` |
| 7 | Accuracy on real tasks (RULER subtasks, LongBench multifieldqa) at B = 16 | `realtask.py` |
| 8 | Decode performance when the materialized union is reused for r steps | `resel.py` |
| 9 | Accuracy of four block selectors at P = 15K, k = 128, B = 16 | `shared_acc.py` with `SELECTOR=` |
| 10 | Trace-driven group throughput against the number of shared prefixes | `sim_serve.py` |

## Figures

| # | What it shows | Script |
|---|---------------|--------|
| 1 | Teaser: three ways to read a shared prefix | `figures/tikz/teaser.tex` |
| 2 | ρ(B): blocks read at k/N_B = 0.27, and the growth per doubling c | `figures/mkfigs.py` (`fig_rho`), measured by `shared_needle.py` |
| 3 | The shared-core, private-tail model of union growth | `figures/tikz/coretail.tex` |
| 4 | Concurrency of requests sharing a long prefix, from the Mooncake trace | `trace_cdf.py` → `figures/mkfigs.py` (`fig_trace`) |
| 5 | UASA overview | `figures/tikz/overview.tex` |
| 6 | Free receptive-field expansion | `figures/tikz/expand.tex` |
| 7 | Budgeted union resizing | `figures/tikz/resize.tex` |
| 8 | Prefix traffic of the materializing and gather-free paths | `figures/tikz/paths.tex`, measured by `kern_micro.py` |
| 9 | Reference-counted union maintenance | `figures/tikz/refcount.tex` |
| 10 | Accuracy/budget Pareto at P = 30K and 120K | `figures/mkfigs.py` (`fig_pareto`), measured by `shared_acc.py` |
| 11 | Decode step time against B on both execution paths | `figures/mkfigs.py` (`fig_tput`), measured by `bench_e2e_pa.py` |
| 12 | Vendor page-attention kernel time and byte rate against union size | `pa_overlap.py` → `figures/mkfigs.py` (`fig_overlap`) |
| 13 | Paired accuracy difference, Uasa-Union minus PerReq-Sparse, with 95% CIs | `figures/mkfigs.py` (`fig_stats`), measured by `shared_acc.py` |
| 14 | Decode-step anatomy at P = 128K, B = 16, for r = 1 and r = 4 | `breakdown.py` → `figures/mkfigs.py` (`fig_anatomy`) |

## Sections without a float

| Section | What it establishes | Script |
|---------|---------------------|--------|
| §II-B Ascend 950PR roofline | BF16 ridge at 258 FLOP/byte; gather bandwidth against segment size | `roof_bf16.py`, `bench_mem.py`, `bench_kernel.py` |
| §III-C Natural queries | ρ(B) on real LongBench documents with human-written questions | `shared_needle.py` with `MODE=rag` |
| §III-C Robustness | Block size × k at equal token budget | `shared_acc.py`, `shared_needle.py` with `BLK=` |
| §IV-C Cost model, Eq. (3) | The four-term fit, IRLS on relative error | `fit_cost2.py` |
| §V Implementation | The vendor fused op does `block_table` and `return_softmax_lse` together; splitting C blocks across the batch dimension recovers bandwidth | `fia_pa.py`, `pa_split.py` |
| §VI Portability | Eq. (3) extrapolated to 950DT and H100; the free-expansion ceiling tracks the ridge point (B ≈ 64, 26, 74) | `project_hw.py` |
| §VII Selection cost and TTFT | Digest build and first selection against prefill time | `prefill_digest.py`, `prefill_time.py` |
| §VII Ablations | Group selection policy (union / vote / norm / floor / cover) and per-layer budget (flat / proportional) | `policy_abl.py` |
| §VII Grouping policy | Random against oracle grouping, worth 2–4% of ρ | `group_oracle.py` |
| §VII Gather-free path | Wall-clock of dense / per-request / union reads of one prefix | `bench_union.py`, `kern_micro.py` |
