# Privacy-Preserving Federated Learning for ECG Arrhythmia Classification

Five-class heartbeat classification on MIT-BIH with a 1D-CNN, comparing centralized and federated (FedAvg, FedProx) training. In the federated setups, signals stay with each simulated client and only model weights are aggregated.

## Repository contents

| Path | Content |
|---|---|
| `assignment-2.ipynb` | Kaggle notebook: data, partitions, model, training, metrics and figures |
| `results/` | Metrics (CSV) and per-round history |
| `results/figures/` | Figures |

## How to run

1. Open the notebook in Kaggle.
2. Add the dataset [`shayanfazeli/heartbeat`](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) with **Add Input**.
3. Set the accelerator to **GPU T4**.
4. Run all cells.

## Dataset

[ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat): pre-segmented MIT-BIH beats of 187 samples.

| Set | N | S | V | F | Q | Total |
|---|---|---|---|---|---|---|
| Train | 72,471 | 2,223 | 5,788 | 641 | 6,431 | 87,554 |
| Test | 18,118 | 556 | 1,448 | 162 | 1,608 | 21,892 |

The data is strongly imbalanced: about 83% of beats are class N.

## Method

- **Cleaning:** rows with NaN or infinite values are dropped.
- **Normalization:** per-beat min-max scaling.
- **Test set:** `mitbih_test.csv`, never used for training. Final values are from round 20.
- **Clients:** K = 5, all taking part in every round (C = 1.0).
- **IID split:** every client has the same class mix.
- **Non-IID split:** Dirichlet (alpha = 0.5) label and quantity skew.
- **Local validation:** 10% of each client's shard, stratified.
- **Model:** three Conv1D blocks (32, 64, 128 channels) with GroupNorm, then a small dense head. 117,957 parameters.
- **Training:** R = 20 rounds, E = 1 local epoch, Adam (lr 0.001), batch size 128, cross-entropy without class weights, seed 42.

| Experiment | Description |
|---|---|
| Centralized | Pooled training data, 20 epochs (reference upper bound) |
| FedAvg IID | FedAvg on the IID split |
| FedAvg Non-IID | FedAvg on the Non-IID split |
| FedProx Non-IID | FedProx (mu = 0.01) on the Non-IID split |

In federated runs the Adam optimizer restarts for each client every round. Centralized training keeps the optimizer state.

### Client data

Non-IID shard sizes (before the validation split):

| Client | N | S | V | F | Q | Total |
|---|---|---|---|---|---|---|
| 1 | 529 | 934 | 82 | 88 | 569 | 2,202 |
| 2 | 82 | 359 | 17 | 1 | 3,129 | 3,588 |
| 3 | 4,881 | 21 | 153 | 408 | 2,562 | 8,025 |
| 4 | 11,891 | 884 | 3,398 | 143 | 165 | 16,481 |
| 5 | 55,088 | 25 | 2,138 | 1 | 6 | 57,258 |

## Results

![Results overview: model comparison](results/figures/comparison_bars.png)

### Final test metrics

| Experiment | Accuracy | Precision (macro) | Precision (weighted) | Recall (macro) | Recall (weighted) | F1 (macro) | F1 (weighted) | ROC-AUC (macro) | PR-AUC (macro) |
|---|---|---|---|---|---|---|---|---|---|
| Centralized | 0.9853 | 0.9281 | 0.9850 | 0.9062 | 0.9853 | 0.9165 | 0.9851 | 0.9933 | 0.9471 |
| FedAvg IID | 0.9811 | 0.9439 | 0.9805 | 0.8516 | 0.9811 | 0.8906 | 0.9800 | 0.9900 | 0.9252 |
| FedAvg Non-IID | 0.9628 | 0.7606 | 0.9563 | 0.6542 | 0.9628 | 0.6898 | 0.9567 | 0.9630 | 0.7904 |
| FedProx Non-IID | 0.9626 | 0.7545 | 0.9569 | 0.6617 | 0.9626 | 0.6920 | 0.9571 | 0.9752 | 0.8498 |

### Per-class recall

| Experiment | N | S | V | F | Q |
|---|---|---|---|---|---|
| Centralized | 0.9946 | 0.7914 | 0.9599 | 0.7963 | 0.9888 |
| FedAvg IID | 0.9971 | 0.6385 | 0.9461 | 0.6975 | 0.9789 |
| FedAvg Non-IID | 0.9980 | 0.4802 | 0.9641 | 0.0000 | 0.8290 |
| FedProx Non-IID | 0.9959 | 0.5090 | 0.9565 | 0.0000 | 0.8470 |

### Per-class F1

| Experiment | N | S | V | F | Q |
|---|---|---|---|---|---|
| Centralized | 0.9926 | 0.8429 | 0.9616 | 0.7963 | 0.9888 |
| FedAvg IID | 0.9903 | 0.7602 | 0.9524 | 0.7635 | 0.9868 |
| FedAvg Non-IID | 0.9822 | 0.6388 | 0.9224 | 0.0000 | 0.9059 |
| FedProx Non-IID | 0.9832 | 0.6659 | 0.8938 | 0.0000 | 0.9172 |

### Performance against communication round

![Test macro F1 by round](results/figures/curve_macro_f1.png)

![Test accuracy by round](results/figures/curve_accuracy.png)

![Test weighted F1 by round](results/figures/curve_weighted_f1.png)

### Confusion matrices

| Centralized | FedAvg IID |
|---|---|
| ![Centralized](results/figures/confusion_matrix_centralized.png) | ![FedAvg IID](results/figures/confusion_matrix_iid.png) |
| **FedAvg Non-IID** | **FedProx Non-IID** |
| ![FedAvg Non-IID](results/figures/confusion_matrix_noniid.png) | ![FedProx Non-IID](results/figures/confusion_matrix_fedprox.png) |

### ROC and precision-recall

![ROC and PR curves](results/figures/roc_pr_curves.png)

### System metrics: communication cost

The model has 117,957 parameters, about 0.47 MB as 32-bit floats. In each round every client downloads the global model and uploads its update. Values are calculated from model size and exclude protocol overhead.

| Experiment | Per round (5 clients) | Total (20 rounds) |
|---|---|---|
| FedAvg IID, FedAvg Non-IID, FedProx | 4.72 MB | 94.4 MB |

Centralized training exchanges no model weights but requires clients to send their raw signals to one place.

## Discussion

### IID vs Non-IID gap

| Metric | IID | Non-IID | IID minus Non-IID |
|---|---|---|---|
| Accuracy | 0.9811 | 0.9628 | 0.0183 |
| Macro F1 | 0.8906 | 0.6898 | 0.2008 |
| Macro recall | 0.8516 | 0.6542 | 0.1974 |

Accuracy drops by less than 2 points, but macro F1 drops by about 20 points. Accuracy hides the damage because most beats are class N.

| Accuracy gap by round | Macro F1 gap by round |
|---|---|
| ![Accuracy gap](results/figures/gap_accuracy.png) | ![Macro F1 gap](results/figures/gap_macro_f1.png) |

### Effect on individual classes

The FedAvg Non-IID model never predicts class F: its recall falls from 0.6975 (IID) to 0. S recall falls from 0.6385 to 0.4802, and Q recall from 0.9789 to 0.8290.

A likely reason is that client 5 holds about 65% of the training data, almost all N and V, and FedAvg weights clients by sample count. Its 1 F beat and 6 Q beats give it little to learn those classes from. This explanation was not tested separately.

### FedProx

FedProx (mu = 0.01) did not close the gap: macro F1 was 0.6920 against 0.6898 for FedAvg, and it also never predicts F. Its PR-AUC (0.8498 against 0.7904) and ROC-AUC (0.9752 against 0.9630) were higher. Only one value of mu and one seed were tried.

### Federated vs centralized

Centralized training reached the highest macro F1 (0.9165). FedAvg IID came within 0.026 of it without moving raw signals. Under Non-IID data the difference grew to 0.227.

## Limitations

- The dataset has no patient IDs, so beats from one patient may appear in both training and test sets. Scores are likely higher than they would be on new patients.
- Each experiment was run with one seed. Small differences may be noise.
- Federated learning keeps raw data local but gives no formal privacy guarantee. Model updates can leak information; differential privacy or secure aggregation would address this.

## Author

Sheikh Raisul Islam, IICT, KUET
