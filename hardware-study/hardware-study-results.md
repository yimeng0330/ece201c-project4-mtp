# Hardware sensitivity — ECE 201C Project 4

## Method
MiMo-7B, BF16, one GPU, prompt 2048, output 128, draft depth 3, acceptance 0.8 (expected 2.952 output tokens per round), batch 32 or 64. All timings and memory results are RAPID-LLM analytical estimates, not physical GPU measurements. Each MTP run uses the corresponding hardware/workload AR baseline. Decode-only speedup excludes prefill.

- `h100-results.csv`: H100 results and additional AR diagnostics reported in the terminal; MTP energy and simulator wall-clock time were not reported.
- `hardware-comparison.csv`: eight matched AR/MTP comparisons (16 simulations: 12 newly run plus four existing A100 simulations). A100 references from `PROJECT4_RESULTS.md` and `case-study-results-v2` in the uploaded case-study-sweep branch; new results from the user's terminal output on Nov 28, 2026 PT. Raw log paths are relative to the repository root; the original local logs are not duplicated in this package.
- Reported speedups and MTP latency are retained at simulator-reported precision. Derived aggregate throughput and new AR average latency use rounded full-decode seconds and may differ slightly from unrounded calculations. AR prefill and total are reported separately; no MTP total inference time is claimed. Bandwidth values use YAML units (`GB` per second in the config); multipliers avoid ambiguity about conversion conventions.

## Findings

| Hardware | B32 speedup | B64 speedup | B32 MTP ms/token | B64 MTP ms/token |
|---|---:|---:|---:|---:|
| A100 0.5x HBM | 2.1570 | 2.0403 | 14.3499 | 21.1656 |
| A100 1x HBM | 2.1773 | 1.8601 | 8.8151 | 14.1015 |
| A100 2x HBM | 1.8877 | 1.5936 | 7.0523 | 11.1405 |
| H100 | 2.2549 | 2.0920 | 6.3867 | 9.2359 |

H100 improves absolute MTP latency and relative MTP speedup at both tested batches. At B64, increasing only A100 bandwidth reduces absolute decode time but decreases relative MTP speedup. B32 is not strictly monotonic across all bandwidths. At B64 the hypothetical 2x bandwidth A100 has faster AR decode than H100, but slower MTP decode. This is consistent with differing compute/memory balance and verification costs, not proof of an operation-level bottleneck. Peak memory is unchanged across hardware configurations at fixed workload (AR/MTP: 41.71/43.64 GiB at B32 and 69.23/71.91 GiB at B64).

## Limitations
The bandwidth variants are hypothetical A100 configurations, not commercial GPU specifications. Original course hardware YAMLs remain untouched. Course instructions specify the original A100 for required evaluation and permit hardware case studies, but also prohibit editing hardware configs; confirm permission to use separate hypothetical configurations before formal submission. The fixed acceptance probability, interpolated round costs, simplified batch scheduling and omission of temporary draft activations are inherited from the project model. Do not generalize the results beyond the modeled workloads.
