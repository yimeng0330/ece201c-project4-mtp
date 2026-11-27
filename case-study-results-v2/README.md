# Project 4 case-study sweep

These RAPID-LLM simulations use the course MiMo-7B configuration on one modeled A100 with 80 GiB of memory. Output length is 128 tokens per sequence. The decode time and throughput exclude prefill. Peak memory covers both prefill and final decode.

## Results

| Study | Configuration | Results |
| --- | --- | --- |
| Draft depth and acceptance | B=32, prompt=2,048, D=1/2/3/4/8, p=0.2–0.9 | [40 results](depth-acceptance.csv) and [speedup heatmap](figures/depth-acceptance.png) |
| Batch size and prompt length | B=1/4/8/16/32/64/128, prompt=1,024/2,048/8,192, MTP D=3 and p=0.8 | [21 matched AR/MTP pairs](batch-prompt.csv) and [memory and throughput figure](figures/capacity-throughput.png) |

At p=0.2, D=1 is fastest at 1.10× speedup over AR. At p=0.8, D=4 reaches 2.19×, about 0.8% faster than D=3. At p=0.9, D=8 reaches 2.72×. Deeper drafts cost more per round and benefit when enough guesses are accepted.

The largest tested batches that fit both AR and MTP are 128, 64, and 16 at prompt lengths of 1K, 2K, and 8K, respectively. MTP decode throughput at those workloads is 6,533, 4,539, and 1,598 tokens/s. At fixed B=16, increasing the prompt from 1K to 8K reduces throughput from 2,576 to 1,598 tokens/s and increases MTP peak memory from 22.44 to 71.91 GiB.

The [two-slide presentation](Project4-Case-Study.pptx) includes the heatmap, capacity comparison, and speaker notes. Each CSV points to evidence by paths relative to the repository root. Cases have separate folders with their YAML, per-run logs, and memory reports. The `capacity_comparison_valid` column identifies rows where both methods fit the modeled GPU.

## Run an example

In PowerShell, use the repository's `.venv` and run from the repository root.

```powershell
./project4-case-study.ps1 -Mode MTP -Batch 32 -PromptTokens 2048 -Depth 4 -Acceptance 0.8 -ArSeconds 2.4567 -PeakMemory
./project4-case-study.ps1 -Mode Pair -Batch 16 -PromptTokens 8192 -Depth 3 -Acceptance 0.8 -PeakMemory
```

The depth sweep simulated the first and last round cost once per D and reused those costs in the existing expected-decode-time model across p. The B=128, 8K MTP point skipped unused backward-pass timing. On the B=16, 8K control, both execution paths reported the same decode time and peak memory.
