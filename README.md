# B2 KV-Cache Compression

This course project implements **B2**, a KV-cache compression pipeline for
transformer attention. B2 groups historical keys with weighted K-means,
reconstructs compact keys and values, and calibrates the resulting attention
mass with NABC/IPF.

The project includes the core implementation, scripts for building compressed
full-model caches, and timing results for a 12-head development configuration.

## Method Overview

For each KV head, B2:

1. Uses post-RoPE keys as the source features.
2. Estimates source exposure from historical reference queries.
3. Applies weighted K-means in key space.
4. Reconstructs compact keys with source-centered softmax matching.
5. Calibrates historical attention mass with NABC/IPF.
6. Reconstructs values using ridge regression.
7. Produces compact keys, values, and attention-mass biases.

For full-model compression, each layer's eight KV heads are assigned one of
three candidate capacities: `[round(0.5t), t, round(1.5t)]`.

## Repository Structure

```text
591_project_kv/
├── code/                         # B2 compression and optimization code
├── config/
│   └── dev_multitask5k.json      # 12-head development configuration
├── entrypoints/
│   ├── measure_b2_multitask5k.py
│   ├── build_b2_fullmodel.py
│   └── build_b2_fullmodel_multi5k.py
├── evidence/                     # Recorded timing results
├── SOURCE_MANIFEST.json
└── verify_snapshot.py
```

## Requirements

- Python 3.10+
- CUDA-capable NVIDIA GPU
- PyTorch with CUDA support
- NumPy
- Triton
- Hugging Face model cache containing `Qwen/Qwen3-4B-Instruct-2507`
- Course experiment assets, including reference queries, model KV caches, and
  the compaction runtime

The entry-point scripts expect the course experiment assets to use the original
`attncompress/research_direction_review` directory layout.

## Running the Project

Run all commands from the repository root.

### 1. Reproduce the 12-head timing experiment

```bash
python entrypoints/measure_b2_multitask5k.py --gpu 0
```

This experiment uses QuALITY article 42 and 5,000 multi-task reference queries.
Its output is written to `results/b2_timing/`.

### 2. Build a full-model B2 cache

```bash
python entrypoints/build_b2_fullmodel.py \
  --gpu 0 \
  --article 42 \
  --budget std \
  --condition_tag demo
```

Use `--budget std` or `--budget high`. The generated per-head payloads and
status file are saved under:

```text
checkpoints/<condition_tag>/M1_B2/
```

### 3. Build the Multi-task-5k full-model cache

The Multi-task-5k builder divides the model's 288 KV heads into resumable
shards. For example, to run shard 0 of 8:

```bash
python entrypoints/build_b2_fullmodel_multi5k.py \
  --gpu 0 \
  --article 44 \
  --budget std \
  --condition-tag demo \
  --shard 0 \
  --shards 8
```

Supported articles are 44 and 49. Run the remaining shard indices (`0` through
`7`) to build the complete cache.

## Development Configuration

The included development configuration uses:

- Model: `Qwen/Qwen3-4B-Instruct-2507`
- QuALITY article: 42
- KV heads: 12
- Total compact atoms: 3,875
- Physical storage: 1,999,500 bytes
- Reference queries: Multi-task 5k

The per-head capacities and full configuration are available in
`config/dev_multitask5k.json`.

## Main Components

| Component | File / Symbol |
|---|---|
| B2 environment | `code/b2_common.py::B2Env` |
| Capacity candidates | `B2Env.level_candidates` |
| Head allocation | `B2Env.alloc_levels` |
| Weighted K-means | `code/fast_sm_opt.py::kmeans_fused` |
| SM/NABC/value reconstruction | `code/nabc_opt.py::BatchedFastSMNABCOptimized` |
| NABC fixed-point solver | `code/nabc_opt.py::ipf_E` |
| Integration interface | `code/nabc_integration.py::NabcOptimized` |

## Results

Recorded development timing and numerical results are included in:

- `evidence/b2_timing.json`
- `evidence/table_J_matched_B2_timing.csv`
