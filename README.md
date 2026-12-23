# Federated Learning for Cross-Hospital Disease Diagnosis with Adaptive Aggregation using Non-IID Medical Data

A simulated federated learning (FL) proof-of-concept experiment studying cross-hospital classification under controlled label-skew heterogeneity. The project compares **FedAvg**, **FedProx**, and a **prevalence-aware Adaptive Aggregation** heuristic across three simulated hospital clients. Although raw records are used locally during model training, preprocessing uses a `StandardScaler` fitted centrally on concatenated training partitions (and the Adaptive rule computes the global positive rate from concatenated training labels). This simulation does **not** provide strict federated privacy.

> **Disclaimer:** This repository is a college research proof of concept on a public benchmark dataset with simulated clients. It is **not** a clinical validation, and the binary target represents higher-than-median disease progression rather than a clinical diagnosis.

---

## Project Overview

Strict privacy regulations and institutional policies prevent hospitals from pooling patient records centrally. Federated learning addresses this by sending a shared global model to each hospital, training locally on institutional data, and aggregating only model parameters on a central server.

In practice, patient populations and disease prevalence vary across hospitals (**Non-IID data**), which can cause local updates to diverge and degrade standard averaging. This project implements a controlled three-hospital label-skew benchmark and transparently evaluates three aggregation strategies—including a candid analysis of a negative result where the adaptive heuristic did not outperform FedProx.

### Key Contributions
1. A reproducible three-hospital label-skew benchmark built from the public `scikit-learn` diabetes-progression dataset.
2. A compact adaptive aggregation heuristic combining client sample size, local validation balanced accuracy, and label-prevalence divergence.
3. A comparison of **FedAvg**, **FedProx**, and **Adaptive Aggregation** reporting five evaluation metrics at Round 30 and tracking global test-set accuracy across 30 communication rounds.
4. A transparent discussion of the results, implied confusion counts, and explicit threats to validity.

---

## Methodology

### Dataset & Non-IID Partition
- **Dataset:** Public `scikit-learn` diabetes-progression dataset (`load_diabetes(as_frame=True)`): **442 records**, **10 baseline features**, continuous progression target.
- **Binarization:** Records with `target >= target.median()` are labeled `1` (positive / higher-than-median progression) and the remainder `0` (negative), giving **221 positive** and **221 negative** samples globally.
- **Simulated Hospitals (controlled label skew, global balance preserved):**

| Client | Total Records ($N$) | Positive | Negative | Positive Rate |
|---|---:|---:|---:|---:|
| Hospital A | 147 | 29 | 118 | 19.73% |
| Hospital B | 147 | 74 | 73 | 50.34% |
| Hospital C | 148 | 118 | 30 | 79.73% |

> *Notebook note:* Cell 2 of `notebooks/Federated_Learning_Mini_Project.ipynb` constructs an initial IID split across the three hospitals, which is completely overwritten by the Non-IID split in Cell 3 before training begins.

### Experimental Setup
- **Train / Validation / Test Split:** Stratified `70% / 15% / 15%` split inside each hospital (`random_state=42`); local test splits are pooled into a **69-sample** global test set (implied 35 positive, 34 negative — *reconstructed from the reported metrics, not directly printed in the notebook*).
- **Preprocessing:** `StandardScaler` fitted on concatenated training partitions across clients *(simulation simplification; no validation/test data or labels are leaked, though strict federated deployments would compute global mean/variance securely)*.
- **Model:** PyTorch logistic regression (`nn.Linear(10, 1)`).
- **Loss & Optimizer:** `BCEWithLogitsLoss`, SGD (`lr = 0.05`).
- **Training Schedule:** 5 local epochs per round, 30 communication rounds, all 3 hospitals participating each round.
- **Reproducibility:** `np.random.seed(42)`, `torch.manual_seed(42)`, and `random_state=42` in `train_test_split`. *(Caveat: `torch.manual_seed(42)` is called once before the three-algorithm loop rather than reset before each run, so FedAvg, FedProx, and Adaptive start from different random initial model weights.)*
- **Original Platform:** Google Colab (`notebooks/Federated_Learning_Mini_Project.ipynb`).
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1-score (threshold `0.5`), and ROC AUC.

### Aggregation Strategies
With $n_k$ training samples at hospital $k$:

1. **FedAvg** (weighted averaging by sample count):
   $$\alpha_k = \frac{n_k}{\sum_j n_j}$$

2. **FedProx** (same aggregation weights as FedAvg, with proximal regularization in the local objective, $\mu = 0.01$):
   $$\mathcal{L}_k^{\text{prox}}(w) = F_k(w) + \frac{\mu}{2}\lVert w - w_t \rVert^2$$

3. **Proposed Adaptive Aggregation** (weights by sample count, validation balanced accuracy $B_k$, and label-prevalence divergence $D_k = |r_k - r_{\text{global}}|$):
   $$q_k = n_k \times (0.5 + B_k) \times \exp(-2 D_k), \qquad \alpha_k = \frac{q_k}{\sum_j q_j}$$

   - Constants `0.5` and `2` are fixed manually (not tuned).
   - *Illustrative skew-penalty weights (full hospital counts):* Using the Cell 3 totals above ($r_{\text{global}} = 0.500$), $D_k \approx 0.303$ (A), $0.003$ (B), and $0.297$ (C). Assuming equal hospital sample counts ($n_k$) and equal validation balanced accuracy ($B_k$), the normalized $\exp(-2 D_k)$ factor alone gives approximately `0.26 : 0.48 : 0.26` (roughly halving the skewed hospitals' influence relative to Hospital B). Including actual hospital sample counts (with $B_k$ still held equal) gives approximately `0.26 : 0.47 : 0.27`.
   - *Actual notebook computation:* The ratios above are illustrative only and are **not** measured per-round weights. In the notebook, both $r_k$ and $r_{\text{global}}$ are computed from the training partitions (`y_train`, 307 samples total, with $r_{\text{global}}$ taken over concatenated training labels), and actual aggregation weights also depend on each hospital's local validation balanced accuracy $B_k$ (neither $B_k$ nor the per-round weights are logged in the notebook).

---

## Reported Results (Round 30)

The table below matches the saved output of the original Colab notebook (`notebooks/Federated_Learning_Mini_Project.ipynb`) on the 69-sample pooled test set:

| Algorithm | Accuracy | Precision | Recall | F1-score | AUC | Reconstructed Counts (TP / FP / FN / TN) | Correct |
|---|---:|---:|---:|---:|---:|---|---:|
| FedAvg | 73.91% | 77.42% | 68.57% | 72.73% | 84.71% | 24 / 7 / 11 / 27 | 51 / 69 |
| **FedProx** | **76.81%** | **82.76%** | **68.57%** | **75.00%** | **85.71%** | 24 / 5 / 11 / 29 | **53 / 69** |
| Adaptive | 73.91% | 79.31% | 65.71% | 71.88% | 85.04% | 23 / 6 / 12 / 28 | 51 / 69 |

> *Note:* The confusion-matrix counts (`TP / FP / FN / TN`) and implied `35` positive / `34` negative test split are mathematical reconstructions from the four rounded metrics printed in Cell 5 (unique for $N \in [50, 90]$); raw predictions and confusion matrices are not computed, generated, or stored in the notebook.

### Key Observations
- **FedProx** achieved the highest Accuracy, Precision, F1-score, and AUC. Directly logged notebook checkpoints record 75.36% at Round 25 and 76.81% at Round 30; the observation that it reached 76.81% around Round 26 is a visual estimate from the original notebook's plotted accuracy curve (`training_accuracy.png`) (the notebook logs stdout only every five rounds: 5, 10, 15, 20, 25, and 30).
- **Adaptive Aggregation** tied FedAvg on Accuracy (73.91%) and slightly edged FedAvg on Precision (79.31% vs. 77.42%) and AUC (85.04% vs. 84.71%), but had lower Recall (65.71%) and F1-score (71.88%). Directly logged notebook checkpoints show 72.46% at Round 20 (vs. FedAvg's 73.91%) and 73.91% at Round 25; the observation that it caught up around Round 24 is a visual estimate from the original notebook's plotted accuracy curve (`training_accuracy.png`) rather than a directly logged stdout value.
- **Statistical Caution:** FedProx's advantage equals **2 extra correct predictions** (`53/69` vs. `51/69`), and all three AUC scores fall within roughly 1 percentage point (`84.71%`–`85.71%`). With a single random seed and small test set, the ranking `FedProx > FedAvg ≈ Adaptive` is indicative rather than conclusive.
- All three models exhibit Recall below Precision, indicating conservative positive-class predictions at the `0.5` threshold.

---

## Limitations & Future Work

### Current Limitations
- The binary label is a median-thresholded disease-progression score, not a clinical diagnosis.
- Simulated hospitals are partitions of a single public dataset differing only in label prevalence.
- Small experiment scale: 3 clients, single random seed (`42`), 69-sample test set, no confidence intervals or significance tests.
- Different random weight initializations across the three methods (`torch.manual_seed(42)` is not reset before each `run_federated` call).
- Adaptive weighting constants (`0.5` and `2`) were hand-chosen without ablation or tuning.
- Low-capacity linear model (logistic regression).
- No privacy or security mechanisms (no secure aggregation, differential privacy, homomorphic encryption, or threat model).

### Planned Future Work
- Multi-seed evaluation with confidence intervals and statistical significance tests.
- Ablation and tuning of the adaptive weighting terms and constants.
- Experiments varying client count, dataset size, and Non-IID skew severity.
- Per-client fairness metrics and additional FL aggregation baselines.
- Privacy-preserving mechanisms (secure aggregation and differential privacy).
- Validation on larger, authorized clinical datasets prior to any clinical claims.

---

## Repository Structure

```text
Adaptive-Federated-Learning-Healthcare/
├── .gitignore                                  # Excludes private/, caches, venvs, .env
├── LICENSE.txt                                 # GNU GPL v3 license
├── README.md                                   # Project documentation (this file)
├── requirements.txt                            # Python dependencies used by the notebook
├── notebooks/
│   └── Federated_Learning_Mini_Project.ipynb   # Original Colab implementation (preserved unchanged)
├── src/                                        # Reserved for modular Python source code
├── configs/                                    # Reserved for experiment configuration files
├── results/                                    # Reserved for saved metrics and generated plots
├── docs/                                       # Reserved for additional methodology notes & diagrams
├── tests/                                      # Reserved for unit tests
├── code/                                       # Legacy placeholder folder (untouched)
└── img/                                        # Legacy placeholder folder (untouched)
```

> Local research drafts and reference files placed under `private/` are excluded from version control via `.gitignore`.

---

## Setup & Reproducibility

### Dependencies
Install the Python libraries used by the original notebook:

```bash
pip install -r requirements.txt
```

Core packages: `numpy`, `pandas`, `scikit-learn`, `torch`, `matplotlib`.

### Running the Original Experiment
1. **Google Colab (recommended for exact original behavior):** Open `notebooks/Federated_Learning_Mini_Project.ipynb` in Colab and run all cells top to bottom. Cell 5 generates `federated_learning_results.csv` and saves the four comparison figures at 300 DPI, and Cell 6 downloads the CSV in Google Colab:
   - `accuracy_comparison.png`
   - `training_accuracy.png` *(despite the filename, this plot displays global **test-set** accuracy across communication rounds, not training accuracy)*
   - `metric_comparison.png`
   - `auc_comparison.png`
2. **Local Jupyter environment:** Install `requirements.txt`, run Cells 1–5, and skip Cell 6 (which calls `google.colab.files.download`).

---

## Key References

1. H. B. McMahan et al., *"Communication-efficient learning of deep networks from decentralized data,"* AISTATS, 2017.
2. T. Li et al., *"Federated optimization in heterogeneous networks,"* MLSys, 2020.
3. P. Kairouz et al., *"Advances and open problems in federated learning,"* Foundations and Trends in Machine Learning, 2021.
4. X. Li et al., *"On the convergence of FedAvg on non-IID data,"* ICLR, 2020.
5. B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, *"Least angle regression,"* The Annals of Statistics, vol. 32, no. 2, pp. 407–499, 2004. *(Benchmark paper cited by `scikit-learn` for `load_diabetes`; not claimed as the original clinical data collection source. [NCSU diabetes dataset mirror](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html).)*
6. F. Pedregosa et al., *"Scikit-learn: Machine learning in Python,"* JMLR, 2011.
7. A. Paszke et al., *"PyTorch: An imperative style, high-performance deep learning library,"* NeurIPS, 2019.

---

## License

This project is licensed under the **GNU General Public License v3.0** — see [LICENSE.txt](LICENSE.txt) for details.
