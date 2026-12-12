# 2602.04042 - Partition Tree vs CART: reproduction summary

**Verdict: `inconclusive`** - The paper's stated Digits dataset (1797 rows, Table 3) does NOT reproduce: 0.6023 +/- 0.0518 vs 0.45 +/- 0.04 (+3.8 sigma). The claimed 0.45 is attainable only on the 5620-row optdigits variant (0.4304, -0.5 sigma), which is not the dataset the paper's Table 3 describes. Either the paper's dataset description and its number are inconsistent, or it used a variant we could not reconcile. The exact numbers as stated are not recovered, so the claim is neither confirmed nor falsified: inconclusive.

## What is verified (the comparison)

Partition Tree beats a log-loss-tuned CART on **5/5 folds in every configuration**:

| dataset | PT | CART | paired gap (CART - PT) | folds won |
|---|---|---|---|---|
| Digits, paper's 1797 rows | 0.6023 +/- 0.0518 | 1.3082 +/- 0.1678 | 0.706 +/- 0.185 | 5/5 |
| Digits, optdigits 5620 | 0.4304 +/- 0.0253 | 0.9844 +/- 0.1416 | 0.554 +/- 0.126 | 5/5 |
| Letter, 20000 | 0.7556 +/- 0.0449 | 1.3882 +/- 0.0970 | 0.633 +/- 0.090 | 5/5 |

## What is not verified (the absolute Digits number)

| dataset | paper (Table 1) | ours | delta (paper sigma) |
|---|---|---|---|
| Digits, **1797 rows (paper Table 3)** | 0.45 +/- 0.04 | **0.6023 +/- 0.0518** | **+3.81** |
| Digits, optdigits 5620 | 0.45 +/- 0.04 | 0.4304 +/- 0.0253 | -0.49 |
| Letter | 0.62 +/- 0.17 | 0.7556 +/- 0.0449 | +0.80 |

The paper's Table 3 states Digits = **1797 samples** (Alpaydin & Kaynak 1998).
On that dataset we get 0.6023 +/- 0.0518 - not 0.45. The 0.4304 result comes
from switching to the 5620-row optdigits variant (`tra` + `tes`). We cannot tell
from the paper whether that is the artefact it used or whether the Table 3 size is
wrong. Both are reported; the dataset switch is **not** presented as a fact.

## Dataset variants (PT, all 5-fold, seed 42)

| variant | n | probability path | mean +/- std | vs 0.45 |
|---|---|---|---|---|
| sklearn digits (paper's stated dataset, Table 3) | 1797 | paper-era raw density | 0.6023 +/- 0.0518 | +3.81 sigma |
| sklearn digits, installed wheel (round 1) | 1797 | post-paper leaf-frequency refinement | 0.7469 +/- 0.0997 | +7.42 sigma |
| UCI optdigits (tra+tes), not the paper's stated dataset | 5620 | post-paper leaf-frequency refinement | 0.5117 +/- 0.0566 | +1.54 sigma |
| UCI optdigits (tra+tes), not the paper's stated dataset | 5620 | paper-era raw density | 0.4304 +/- 0.0253 | -0.49 sigma |

## Five hypotheses (round 2)

| # | hypothesis | outcome |
|---|---|---|
| 1 | candidate split points per split (16-256 in round 1) | rejected |
| 2 | larger Optuna budget / wider search space | rejected as the cause |
| 3 | tuning artefacts: grid vs TPE, refit-on-all | rejected |
| 4 | unexplored library knobs (loss, min_volume_fraction, min_samples_x/y, defaults) | rejected |
| 5 | dataset identity + code drift after the paper | accepted as the explanation, but it exposes a dataset discrepancy rather than confirming the paper's stated setup |

## Protocol

UCI optdigits (5620 = optdigits.tra 3823 + optdigits.tes 1797) and UCI letter (20000), plus the paper's stated sklearn digits (1797); StratifiedKFold(5, shuffle, seed 42) shared by both models; one Optuna TPE study per (dataset, model) minimising mean 5-fold log-loss; Partition Tree 0.0.6 with the post-paper per-leaf frequency refinement disabled (paper-era raw piecewise density); CART = DecisionTreeClassifier(criterion='log_loss').

## Claim-list discrepancy

The hackathon claim list quotes CART 1.48+/-0.22 (Digits) and 1.42+/-0.06 (Letter). The paper's Table 1 actually reports 1.59+/-0.28 and 1.43+/-0.08. We test the paper's Table 1 values; the claim-list text is off by 0.11 nats on Digits.

Rebuild with `python code/build_artifacts.py` (from the archived logs) or run the
whole thing with `python run_all.py`. Per-fold table: `results/fold_table.csv`.
Figure: `results/figure_fold_logloss.svg`.
