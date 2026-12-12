# Partition Trees: Conditional Density Estimation over General Outcome Spaces (arXiv:2602.04042)

On Digits (1797 samples), a single Partition Tree is claimed to reach 0.45 +/- 0.04 log-loss versus 1.59 +/- 0.28 for CART; on Letter (20000 samples), the claim is 0.62 +/- 0.17 versus 1.43 +/- 0.08.

Result: inconclusive.

## Reproduce

Install the pinned environment from `env/` (for example, `pip install -r env/requirements.txt`), clone the upstream `partition_tree` repository at commit `6ffa16ba71bbc4ff37d7025cf97410d993797ade` and build it, then run:

```bash
python run_all.py
```

Outputs: `results/verdict.json`, `results.json`, `results/summary.md`, `results/fold_table.csv`, and `results/figure_fold_logloss.svg`.

Compute: 8 vCPU, 32 GB memory per run

## Links

- Space: https://huggingface.co/spaces/Lonelyguyse1/neurips26-repro-2602.04042-partition-tree
- Dataset: https://huggingface.co/datasets/Lonelyguyse1/neurips26-repro-trace-2602.04042-partition-tree
