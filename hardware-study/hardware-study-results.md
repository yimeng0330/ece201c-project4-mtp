### Hardware Specifications and Peak Compute Throughput

The theoretical peak BF16 compute throughput is derived
directly from the RAPID-LLM hardware configuration files:

```text
Peak TFLOPS = (SM count × Tensor Cores per SM
             × FLOPs per Tensor Core per cycle
             × Clock frequency in GHz) / 1000
```

| Hardware | SMs | Tensor Cores/SM | FLOPs/Core/Cycle | Clock (GHz) | Peak BF16 TFLOPS | HBM BW (config value) | Capacity (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A100 | 108 | 4 | 512 | 1.41 | 311.87 | 1986 | 80 |
| H100 | 132 | 4 | 1024 | 1.83 | 989.43 | 3350 | 80 |
| A100 (0.5× HBM)* | 108 | 4 | 512 | 1.41 | 311.87 | 993 | 80 |
| A100 (2× HBM)* | 108 | 4 | 512 | 1.41 | 311.87 | 3972 | 80 |

Calculations:

- A100: 108 × 4 × 512 × 1.41 / 1000 = 311.87 TFLOPS
- H100: 132 × 4 × 1024 × 1.83 / 1000 = 989.43 TFLOPS

Compared with A100, H100 provides approximately 3.17×
the theoretical peak compute throughput and 1.69×
the configured HBM bandwidth. This difference motivates
our investigation of how compute-to-memory balance affects
MTP drafting and multi-position verification.

The bandwidth-only ablation isolates HBM bandwidth while
keeping all other A100 hardware parameters unchanged.

\* Hypothetical hardware configurations, not commercially
available GPU variants. All compute figures represent
theoretical modeled peaks rather than achieved throughput.

**Source:**
- `configs/hardware-config/course_project/a100_80GB_1gpu.yaml`
- `configs/hardware-config/course_project/H100_SXM5_80GB.yaml`

All reported performance results are analytical RAPID-LLM
simulations, not physical GPU benchmarks.
