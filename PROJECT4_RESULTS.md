# ECE 201C Project 4 — MTP results

RAPID-LLM analytical estimates for the course MiMo-7B configuration on one A100 with 80 GiB of memory. The prompt is 2048 tokens in every experiment. MTP drafts three tokens per round (`D=3`) and verifies four positions in one target-model call (`q=4`).

## How to read the ratios

| Metric | Calculation | Interpretation |
|---|---|---|
| Full decode speedup | AR time for all requested output tokens ÷ expected MTP time for the same output | Above 1× means MTP finishes decoding faster. MTP time includes drafting and verification across all rounds. Both sides exclude prefill. |
| First verification cost ratio | Time for one four-position target-model call ÷ time for the first one-position AR step | Above 1× means the verification call takes longer than one AR step. Any correction or bonus token comes from that same target-model call. |
| First full-round cost ratio | (Time for three drafts + time for verification) ÷ time for the first AR step | Compares the cost of the whole MTP round with one AR step. Average output per MTP round depends on the acceptance probability. |

## Required evaluation

| Batch | Output tokens per request | AR decode (s) | AR ms/token | AR final decode memory (GiB) | MTP final decode memory (GiB) | AR peak (GiB) | MTP peak (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 128 | 2.4567 | 19.1930 | 23.77 | 25.78 | 41.71 | 43.64 |
| 32 | 256 | 4.9525 | 19.3457 | 24.33 | 26.39 | 41.71 | 43.64 |
| 64 | 128 | 3.3575 | 26.2305 | 33.34 | 36.19 | 69.23 | 71.91 |
| 64 | 256 | 6.7932 | 26.5359 | 34.47 | 37.41 | 69.23 | 71.91 |

| Batch | Output tokens per request | Acceptance `p` | Expected output tokens per round | MTP decode (s) | MTP ms/token | Full decode speedup vs. AR |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 128 | 0.8 | 2.952 | 1.1283 | 8.8151 | 2.1773× |
| 32 | 128 | 0.6 | 2.176 | 1.5269 | 11.9293 | 1.6089× |
| 32 | 256 | 0.8 | 2.952 | 2.2633 | 8.8409 | 2.1882× |
| 32 | 256 | 0.6 | 2.176 | 3.0666 | 11.9790 | 1.6150× |
| 64 | 128 | 0.8 | 2.952 | 1.8050 | 14.1015 | 1.8601× |
| 64 | 128 | 0.6 | 2.176 | 2.4427 | 19.0834 | 1.3745× |
| 64 | 256 | 0.8 | 2.952 | 3.6275 | 14.1699 | 1.8727× |
| 64 | 256 | 0.6 | 2.176 | 4.9151 | 19.1996 | 1.3821× |

All four workloads peak during prefill. The model reserves memory for all three draft modules and their KV, so both acceptance probabilities share a peak for the same workload. Peak memory rises by 1.93 GiB at batch 32 and 2.68 GiB at batch 64. The largest modeled peak leaves 8.09 GiB of headroom. Increasing the requested output from 128 to 256 increases final decode memory, but prefill still sets the overall peak.

## Case study 1 — Batch size

Fixed at 128 output tokens per request and `p=0.8`. The first AR step is reported to the nearest 0.1 ms. Ratios using it are approximate.

| Batch | First AR step (ms) | Three drafts (ms) | First verification (ms) | First full round (ms) | Verification / AR step | Full round / AR step | AR decode (s) | MTP decode (s) | MTP ms/token | Full decode speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 13.9 | 3.1234 | 14.2624 | 17.3858 | ~1.03× | ~1.25× | 1.7811 | 0.7632 | 5.9626 | 2.3337× |
| 32 | 19.0 | 3.5944 | 21.9859 | 25.5803 | ~1.16× | ~1.35× | 2.4567 | 1.1283 | 8.8151 | 2.1773× |
| 64 | 25.9 | 4.2224 | 36.6203 | 40.8427 | ~1.41× | ~1.58× | 3.3575 | 1.8050 | 14.1015 | 1.8601× |

At the same acceptance probability, each round produces 2.952 tokens on average. The first verification is roughly 3% more expensive than an AR step at batch 8, and 41% more expensive at batch 64. This rising relative cost explains part of the decline in full-decode speedup as batch size increases. For the same workload, batch 64 still has higher aggregate MTP decode throughput than batch 32 (about 4,539 vs. 3,630 tokens/s).

## Case study 2 — Acceptance probability

Fixed at batch 64 and 128 output tokens per request. The AR reference is 3.3575 s.

| Acceptance `p` | Expected output tokens per round | MTP decode (s) | MTP ms/token | Full decode speedup vs. AR |
|---:|---:|---:|---:|---:|
| 0.8 | 2.952 | 1.8050 | 14.1015 | 1.8601× |
| 0.6 | 2.176 | 2.4427 | 19.0834 | 1.3745× |
| 0.3 | 1.417 | 3.7364 | 29.1906 | 0.8986× |

The first full round costs 40.8427 ms for all three settings. Lower acceptance reduces useful output per round, increasing the expected number of rounds. At `p=0.3`, MTP takes about 11.3% longer than AR. The tested break-even interval is `0.3 < p < 0.6` for this workload.

## Reproducing the results

Use the course A100 configuration and the corresponding workload YAML. For example, run these from the repository root with the project Python environment active:

```sh
python -X utf8 run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml --model_config mimo_ar_b64_s2048_o128.yaml
python -X utf8 mtp_round.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml --model_config mimo_ar_b64_s2048_o128.yaml --num_guesses 3 --acceptance_probability 0.8 --full-decode --ar-decode-seconds 3.3575 --peak-memory
```

The MTP memory report is written to `memory-summary/memory_capacity_comparison.txt`. Save a copy for each workload.

The MTP timing model uses first and last context samples, interpolates the cost of a round, and averages over possible accepted prefixes until the requested token count is reached. The memory model counts resident draft-module weights and KV and uses a four-position target-model decode graph. Draft-module temporary activations are outside the reported memory estimate. The acceptance probabilities are experiment inputs.
