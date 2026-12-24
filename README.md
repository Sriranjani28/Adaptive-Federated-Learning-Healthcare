# Federated Learning for Cross-Hospital Disease Diagnosis with Adaptive Aggregation using Non-IID Medical Data

A simulated federated learning (FL) proof-of-concept experiment studying cross-hospital classification under controlled label-skew heterogeneity. The project compares **FedAvg**, **FedProx**, and a **prevalence-aware Adaptive Aggregation** heuristic across three simulated hospital clients.

Although raw records are used locally during model training, preprocessing uses a `StandardScaler` fitted centrally on concatenated training partitions, and the Adaptive rule computes the global positive rate from concatenated training labels. This simulation does **not** provide strict federated privacy.

> **Disclaimer:** This repository is a college research proof of concept on a public benchmark dataset with simulated clients. It is **not** a clinical validation, and the binary target represents higher-than-median disease progression rather than a clinical diagnosis.

---

## Project Overview

Strict privacy regulations and institutional policies prevent hospitals from pooling patient records centrally. Federated learning addresses this by sending a shared global model to each hospital, training locally on institutional data, and aggregating model parameters on a central server.

In practice, patient populations and disease prevalence vary across hospitals (**Non-IID data**), which can cause local updates to diverge and degrade standard averaging. This project implements a controlled three-hospital label-skew benchmark and transparently evaluates three aggregation strategies, including a candid analysis of a negative result where the adaptive heuristic did not outperform FedProx.

### Key Contributions

1. A reproducible three-hospital label-skew benchmark built from the public `scikit-learn` diabetes-progression dataset.
2. A compact adaptive aggregation heuristic combining client sample size, local validation balanced accuracy, and label-prevalence divergence.
3. A comparison of **FedAvg**, **FedProx**, and **Adaptive Aggregation**, reporting five evaluation metrics at Round 30 and tracking global test-set accuracy across 30 communication rounds.
4. A transparent discussion of the results, implied confusion counts, and explicit threats to validity.

---

## Methodology

### Dataset & Non-IID Partition

- **Dataset:** Public `scikit-learn` diabetes-progression dataset (`load_diabetes(as_frame=True)`): **442 records**, **10 baseline features**, and a continuous progression target.
- **Binarization:** Records with `target >= target.median()` are labelled `1` (positive / higher-than-median progression), and the remainder `0` (negative), giving **221 positive** and **221 negative** samples globally.
- **Simulated Hospitals:** The dataset is divided into three simulated hospitals with controlled label skew while preserving global class balance.

| Client | Total Records | Positive | Negative | Positive Rate |
|---|---:|---:|---:|---:|
| Hospital A | 147 | 29 | 118 | 19.73% |
| Hospital B | 147 | 74 | 73 | 50.34% |
| Hospital C | 148 | 118 | 30 | 79.73% |

> **Notebook note:** Cell 2 of `notebooks/Federated_Learning_Mini_Project.ipynb` constructs an initial IID split across the three hospitals. This split is completely overwritten by the Non-IID split in Cell 3 before training begins.

### Experimental Setup

- **Train / Validation / Test Split:** Stratified `70% / 15% / 15%` split inside each hospital (`random_state=42`). Local test splits are pooled into a **69-sample** global test set (implied 35 positive and 34 negative, reconstructed from the reported metrics rather than directly printed in the notebook).
- **Preprocessing:** `StandardScaler` fitted on concatenated training partitions across clients. This is a simulation simplification; strict federated deployments would need to calculate global preprocessing statistics securely.
- **Model:** PyTorch logistic regression (`nn.Linear(10, 1)`).
- **Loss & Optimizer:** `BCEWithLogitsLoss`, SGD (`lr = 0.05`).
- **Training Schedule:** 5 local epochs per round, 30 communication rounds, and all 3 hospitals participating in each round.
- **Reproducibility:** `np.random.seed(42)`, `torch.manual_seed(42)`, and `random_state=42` in `train_test_split`.
- **Initialization Caveat:** `torch.manual_seed(42)` is called once before the three-algorithm loop rather than reset before each run. Therefore, FedAvg, FedProx, and Adaptive start from different random initial model weights.
- **Original Platform:** Google Colab (`notebooks/Federated_Learning_Mini_Project.ipynb`).
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1-score (threshold `0.5`), and ROC AUC.

### Aggregation Strategies

Let \(n_k\) represent the number of training samples at hospital \(k\).

**1. FedAvg — Federated Averaging**

FedAvg combines the local model parameters using weights proportional to each hospital's training sample count.

\[
\alpha_k = \frac{n_k}{\sum_j n_j}
\]

**2. FedProx — Federated Proximal**

FedProx uses the same aggregation weights as FedAvg but adds a proximal regularization term to the local objective to limit local model drift.

\[
\mathcal{L}_k^{prox}(w) =
F_k(w) + \frac{\mu}{2}\lVert w-w_t\rVert^2
\]

Here, \(\mu = 0.01\).

**3. Proposed Adaptive Aggregation**

The proposed adaptive rule considers three factors:

- Local training sample count (\(n_k\)).
- Local validation balanced accuracy (\(B_k\)).
- Difference between the hospital's positive-class rate and the global positive-class rate (\(D_k\)).

\[
D_k = |r_k-r_{global}|
\]

\[
q_k = n_k \times (0.5+B_k)\times \exp(-2D_k)
\]

\[
\alpha_k = \frac{q_k}{\sum_j q_j}
\]

The constants `0.5` and `2` are fixed manually and have not been tuned.

**Illustrative skew-penalty weights:** Using the full hospital counts, the divergence values are approximately 0.303 for Hospital A, 0.003 for Hospital B, and 0.297 for Hospital C. Assuming equal sample counts and equal validation balanced accuracy, the normalized skew-penalty factors alone give approximately `0.26 : 0.48 : 0.26`.

These ratios are illustrative, not measured per-round aggregation weights. In the notebook, the positive rates are calculated from the training partitions (`y_train`, 307 samples in total). Actual aggregation weights also depend on each hospital's local validation balanced accuracy. The notebook does not log the per-round weights or validation balanced accuracy values.

---

## Reported Results (Round 30)

The following table matches the saved output of the original Colab notebook (`notebooks/Federated_Learning_Mini_Project.ipynb`) on the 69-sample pooled test set.

| Algorithm | Accuracy | Precision | Recall | F1-score | AUC | Reconstructed Counts (TP / FP / FN / TN) | Correct |
|---|---:|---:|---:|---:|---:|---|---:|
| FedAvg | 73.91% | 77.42% | 68.57% | 72.73% | 84.71% | 24 / 7 / 11 / 27 | 51 / 69 |
| **FedProx** | **76.81%** | **82.76%** | **68.57%** | **75.00%** | **85.71%** | 24 / 5 / 11 / 29 | **53 / 69** |
| Adaptive | 73.91% | 79.31% | 65.71% | 71.88% | 85.04% | 23 / 6 / 12 / 28 | 51 / 69 |

> **Note:** The confusion-matrix counts (TP / FP / FN / TN) and the implied 35-positive / 34-negative test split are mathematical reconstructions from the rounded metrics printed in Cell 5. Raw predictions and confusion matrices are not directly computed, generated, or stored in the notebook.

### Key Observations

- **FedProx** achieved the highest Accuracy, Precision, F1-score, and AUC. Directly logged notebook checkpoints record 75.36% at Round 25 and 76.81% at Round 30. The observation that it reached 76.81% around Round 26 is a visual estimate from the plotted accuracy curve.
- **Adaptive Aggregation** tied FedAvg on Accuracy (73.91%) and slightly exceeded FedAvg on Precision (79.31% vs. 77.42%) and AUC (85.04% vs. 84.71%). However, it had lower Recall (65.71%) and F1-score (71.88%).
- Directly logged checkpoints show Adaptive at 72.46% at Round 20 and 73.91% at Round 25. The observation that it caught up around Round 24 is a visual estimate from the plotted curve, not a directly logged output.
- **Statistical Caution:** FedProx's advantage equals only **2 extra correct predictions** (53/69 vs. 51/69). All three AUC scores fall within approximately one percentage point (84.71%–85.71%). With a single random seed and a small test set, the ranking `FedProx > FedAvg ≈ Adaptive` is indicative rather than conclusive.
- All three models exhibit Recall below Precision, indicating conservative positive-class predictions at the `0.5` threshold.

---

## Project Diagrams

The following diagrams illustrate the data flow, system architecture, federated learning workflow, and UML design of the proposed system.

### Data Flow Diagrams

- [DFD Level 0 – Context Diagram](docs/diagrams/01_DFD_Level0_Context_Diagram.png)
- [DFD Level 1](docs/diagrams/02_DFD_Level1.png)

### System Architecture

- [System Architecture Diagram](docs/diagrams/03_System_Architecture_Diagram.png)

### Federated Learning Workflow

- [Federated Learning Workflow Flowchart](docs/diagrams/04_Federated_Learning_Workflow_Flowchart.png)

### UML Diagrams

- [UML Use Case Diagram](docs/diagrams/05_UML_Use_Case_Diagram.png)
- [UML Activity Diagram](docs/diagrams/06_UML_Activity_Diagram.png)
- [UML Sequence Diagram](docs/diagrams/07_UML_Sequence_Diagram.png)

**Editable diagrams:** The corresponding seven `.drawio` source files are also available in the same `docs/diagrams/` directory.

---

## Limitations & Future Work

### Current Limitations

- The binary label is a median-thresholded disease-progression score, not a clinical diagnosis.
- Simulated hospitals are partitions of a single public dataset differing only in label prevalence.
- Small experiment scale: 3 clients, a single random seed (`42`), and a 69-sample test set, with no confidence intervals or significance tests.
- Different random weight initializations across the three methods (`torch.manual_seed(42)` is not reset before each `run_federated` call).
- Adaptive weighting constants (`0.5` and `2`) were hand-chosen without ablation or tuning.
- Low-capacity linear model (logistic regression).
- No privacy or security mechanisms were implemented, including secure aggregation, differential privacy, or homomorphic encryption. No threat model was evaluated.
- Centralized preprocessing and calculation of the global positive rate mean the experiment does not demonstrate a fully privacy-preserving federated deployment.

### Planned Future Work

- Multi-seed evaluation with confidence intervals and statistical significance tests.
- Ablation studies and tuning of the adaptive weighting terms and constants.
- Experiments varying client count, dataset size, and Non-IID skew severity.
- Per-client fairness metrics and additional FL aggregation baselines.
- Privacy-preserving mechanisms such as secure aggregation and differential privacy.
- Validation on larger, authorized clinical datasets before making any clinical claims.

---

## Repository Structure

```text
Adaptive-Federated-Learning-Healthcare/
├── .gitignore                                  # Excludes private/, caches, venvs, .env
├── LICENSE.txt                                 # GNU GPL v3 license
├── README.md                                   # Project documentation
├── requirements.txt                            # Python dependencies
├── notebooks/
│   └── Federated_Learning_Mini_Project.ipynb   # Original Colab implementation
├── src/                                        # Reserved for modular Python source code
├── configs/                                    # Reserved for experiment configuration files
├── results/                                    # Reserved for saved metrics and generated plots
├── docs/
│   └── diagrams/                               # 7 PNG diagrams and 7 editable Draw.io files
├── tests/                                      # Reserved for unit tests
├── code/                                       # Legacy placeholder folder
└── img/                                        # Legacy placeholder folder
```

> Local research drafts and reference files placed under `private/` are excluded from version control via `.gitignore`.

---

## Setup & Reproducibility

### Dependencies

Install the Python libraries used by the original notebook:

```bash
pip install -r requirements.txt
```

Core packages:

- `numpy`
- `pandas`
- `scikit-learn`
- `torch`
- `matplotlib`

### Running the Original Experiment

**1. Google Colab (recommended for the original experiment)**

Open `notebooks/Federated_Learning_Mini_Project.ipynb` in Google Colab and run all cells from top to bottom.

Cell 5 generates `federated_learning_results.csv` and saves four comparison figures at 300 DPI:

- `accuracy_comparison.png`
- `training_accuracy.png`
- `metric_comparison.png`
- `auc_comparison.png`

> **Plot note:** Despite its filename, `training_accuracy.png` displays global test-set accuracy across communication rounds, not training accuracy.

Cell 6 downloads the CSV using Google Colab's download functionality.

**2. Local Jupyter Environment**

Install the dependencies using `requirements.txt`, run Cells 1–5, and skip Cell 6 because it calls `google.colab.files.download`.

---

## References

The following references are retained from the research paper. The original reference numbering is preserved, including the healthcare-related references [12]–[14] and the PyTorch reference [15].

[1] H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, "Communication-efficient learning of deep networks from decentralized data," in *Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS)*, PMLR, vol. 54, 2017, pp. 1273–1282.

[2] T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, and V. Smith, "Federated optimization in heterogeneous networks," in *Proceedings of Machine Learning and Systems (MLSys)*, vol. 2, 2020, pp. 429–450.

[3] P. Kairouz et al., "Advances and open problems in federated learning," *Foundations and Trends in Machine Learning*, vol. 14, no. 1–2, pp. 1–210, 2021.

[4] T. Li, A. K. Sahu, A. Talwalkar, and V. Smith, "Federated learning: Challenges, methods, and future directions," *IEEE Signal Processing Magazine*, vol. 37, no. 3, pp. 50–60, May 2020.

[5] N. Rieke et al., "The future of digital health with federated learning," *npj Digital Medicine*, vol. 3, Art. no. 119, 2020.

[6] M. J. Sheller et al., "Federated learning in medicine: Facilitating multi-institutional collaborations without sharing patient data," *Scientific Reports*, vol. 10, Art. no. 12598, 2020.

[7] J. Xu, B. S. Glicksberg, C. Su, P. Walker, J. Bian, and F. Wang, "Federated learning for healthcare informatics," *Journal of Healthcare Informatics Research*, vol. 5, no. 1, pp. 1–19, 2021.

[8] X. Li, K. Huang, W. Yang, S. Wang, and Z. Zhang, "On the convergence of FedAvg on non-IID data," in *Proceedings of the International Conference on Learning Representations (ICLR)*, 2020.

[9] T.-M. H. Hsu, H. Qi, and M. Brown, "Measuring the effects of non-identical data distribution for federated visual classification," arXiv:1909.06335, 2019.

[10] B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," *The Annals of Statistics*, vol. 32, no. 2, pp. 407–499, 2004.

[11] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[12] S. Markkandan, N. P. G. Bhavani, and S. S. Nath, "A privacy-preserving expert system for collaborative medical diagnosis across multiple institutions using federated learning," *Scientific Reports*, vol. 14, Art. no. 22354, 2024, doi: 10.1038/s41598-024-73334-7.

[13] U. Hemavathi and A. C. V. Medona, "AI-based interactive agent for health care using NLP and deep learning," in *Information and Communication Technology for Competitive Strategies (ICTCS 2021)*, Lecture Notes in Networks and Systems, vol. 400, Springer, Singapore, 2023, pp. 11–18, doi: 10.1007/978-981-19-0095-2_2.

[14] S. Saranya, M. Vijay Anand, and T. RajesKumar, "Expert system using artificial intelligence techniques for diabetes," *Design Engineering*, no. 8, pp. 3688–3700, 2021.

[15] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019, pp. 8024–8035.

---

## License

This project is licensed under the **GNU General Public License v3.0**. See [LICENSE.txt](LICENSE.txt) for details.
