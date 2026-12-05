# When Should Historical Patterns Be Reused? Evaluating Retrieval Reliability After Distribution Shifts

Experimental code and IEEE conference paper investigating when reusing historical time-series segments improves or degrades forecasting accuracy after distribution shifts, and whether validating each retrieved continuation individually against a recently observed interval prevents contamination from divergent trajectories.

**Authors:** Guilherme Laurentino Santos, Heitor Nascimento Briano, and Hugo Coelho de Barros Lima  
**Institution:** Centro de Informática (CIn), Universidade Federal de Pernambuco (UFPE) — Recife, PE, Brazil

---

## Overview

Retrieval-augmented time-series forecasters search the historical series for segments that resemble the recent behavior and use their observed continuations to assist prediction. However, under distribution shifts, segments with similar past shapes can evolve differently, causing similarity-only retrieval to degrade forecast accuracy.

We evaluate a **leakage-free individual validation rule**:
1. At forecast origin $t$, the most recent $M$ observations ($V_t = y_{t-M+1:t}$, with $M = H$) are held out of the retrieval query.
2. Historical candidates are retrieved using the anchor window $Q_t = y_{t-M-L+1:t-M}$ (z-normalized Euclidean distance) and level-aligned via the last four anchor points.
3. Each candidate's first $M$ continuation steps ($c_j^v$) are scored on $V_t$ and kept only if $\mathrm{MAE}(c_j^v, V_t) \le \gamma \cdot e_{\mathrm{ref}}$, where $e_{\mathrm{ref}}$ is the out-of-sample error of the truncated-history forecaster issued at $t-M$.
4. Approved continuations ($c_j^f$) are averaged and blended with the truncated forecast ($\alpha = 0.5$); if no candidate passes, the model falls back to the truncated forecast.

---

## Experimental Setup

- **Forecasters (3 paradigms):**
  - `Chronos-Bolt-small` (zero-shot foundation model, median forecast, context capped at 512 steps)
  - `DLinear` (moving-average trend/seasonal decomposition + linear layers)
  - `LightGBM` (global direct multi-horizon gradient-boosted trees)
- **Strategies Compared:** Full history, Truncated history (post-shift), Conventional similarity retrieval, Aggregate calibration (block-level $\alpha$ tuning on $V_t$), Individual filtering (proposed), and Recent-query retrieval (extra baseline).
- **Datasets & Scenarios (128 rolling-origin episodes, 1,024 origins):**
  - *Synthetic suite (80 episodes, 20 seeds each):* Permanent break (level, trend, frequency), Recurrent regime, Deceptive similarity, and Deceptive similarity with late divergence (negative control).
  - *Real-world datasets (48 episodes):* `Traffic` (8 stratified freeway sensors, 3 change points each) and `Exchange Rate` (8 daily currency series, 3 change points each), with change points detected via a two-window scan statistic.
- **Metrics & Statistical Testing:** Normalized MAE (NMAE), Normalized RMSE (NRMSE), and sMAPE (%), evaluated with paired two-sided Wilcoxon signed-rank tests and Holm multiple-testing correction.

---

## Key Findings

- **Similarity-only retrieval is unsafe by default:** Conventional retrieval increased NMAE over truncated history by up to **+120%** for a single forecaster/scenario and worsened forecasts after permanent breaks (+19.6%) and on Exchange Rate (+63.3%).
- **Consistent improvement over conventional retrieval:** Individual validation reduced the error of conventional retrieval across **all six scenarios** (by **3.9% to 35.5%**, Holm-adjusted $p < 0.05$).
- **Regime-dependent behavior:** Individual filtering achieved the best overall accuracy under **deceptive similarity** (**-27.8%** vs. truncation, generator-compatibility AUC = 0.99) and **permanent breaks** (NMAE 0.116 vs. 0.132), and beat truncation on **Traffic** (**-15.8%**). Full history and aggregate calibration performed better when regimes recurred, while retrieval offered no gain on Exchange Rate series (where future trajectories are weakly related to past similarity).
- **Negative control confirmation:** When divergence occurs only after the validation interval $V_t$, compatibility discrimination drops to chance ($\mathrm{AUC} \approx 0.51$), confirming the boundary of past-interval validation.

---

## Repository Structure

```text
├── retrieval-reliability-distribution-shifts.pdf   # Compiled IEEE conference paper (7 pages)
├── projeto_final.ipynb                             # Full reproducible experimental pipeline
├── main.tex                                        # IEEEtran LaTeX source
├── tab_nmae.tex                                    # Table I: NMAE across scenarios and models
├── tab_tests.tex                                   # Table II: Paired Wilcoxon + Holm tests
├── tab_diag.tex                                    # Table III: Filter approval & AUC diagnostics
├── fig_examples.png                                # Synthetic scenario examples
├── fig_relative_nmae.png                           # Relative NMAE change vs. truncated baseline
├── fig_error_over_time.png                         # NMAE across post-change forecast origins
└── fig_sensitivity.png                             # Hyperparameter sensitivity heatmaps (alpha, gamma)
```

> **Note:** The experimental notebook (`projeto_final.ipynb`) contains code, plots, and tables in English with section explanations written in Portuguese.

---

## Reproducing the Experiments

1. Open `projeto_final.ipynb` in Google Colab or a local Jupyter environment with Python 3.10+.
2. Install the required packages (`chronos-forecasting`, `lightgbm`, `torch`, `scipy`, `pandas`, `numpy`, `matplotlib`, `tqdm`).
3. Run all cells (`Runtime > Run all`). The notebook automatically downloads the `Traffic` and `Exchange Rate` datasets from the Time-Series-Library repository, executes all 128 episodes with fixed seed `42`, runs statistical tests, and exports tables and figures to `resultados/`.
   - Set `QUICK = True` in Section 1 for a fast smoke test (~2–3 minutes); keep `QUICK = False` for the full paper benchmark (~9 minutes on CPU).
