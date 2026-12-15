# Strategy: how the churn model was built

This document records the end-to-end strategy actually followed to build the churn model, and why each choice was made: problem framing, data, validation, features, model selection, hyperparameters, calibration, the decision threshold, evaluation, explanations and deployment.

It is the **as-built** account. The plan it started from is [`development_strategy.md`](development_strategy.md) and the scope is in [`project_spec.md`](project_spec.md); where the build departed from the plan, the departure and its evidence are listed in [section 7](#7-decision-log). Every number below comes from a report in [`reports/`](../reports/) and can be reproduced with the commands in [section 11](#11-reproducing-the-results).

## Contents

1. [Summary](#1-summary)
2. [Problem framing and success criteria](#2-problem-framing-and-success-criteria)
3. [Data](#3-data)
4. [Principles that shaped the process](#4-principles-that-shaped-the-process)
5. [Pipeline overview](#5-pipeline-overview)
6. [Stage by stage](#6-stage-by-stage)
7. [Decision log](#7-decision-log)
8. [How overfitting and leakage were guarded](#8-how-overfitting-and-leakage-were-guarded)
9. [Limitations and risks](#9-limitations-and-risks)
10. [What comes next](#10-what-comes-next)
11. [Reproducing the results](#11-reproducing-the-results)
12. [Glossary](#12-glossary)

## 1. Summary

| Question | Answer |
|---|---|
| What is predicted? | Whether a telecom customer churns, so a retention team knows who to contact |
| Data | Orange/BigML churn set (OpenML 40701): 5,000 customers, 19 predictors, 14.1% churn |
| Final model | Plain CatBoost (depth 5, learning rate 0.124, `l2_leaf_reg` 17.4, 200 iterations), isotonic calibration, decision threshold 0.23 |
| How it was chosen | Boosting beat logistic regression by +0.36 PR-AUC; class weights and oversampling gave no gain; tuning gave no accuracy gain but less overfitting and a model one fifth the size |
| Test result (read once) | PR-AUC 0.900 (0.854 - 0.941), ROC-AUC 0.921 (0.881 - 0.956), recall 0.858, precision 0.992 at threshold 0.23 |
| Is it good enough? | It met the pre-registered criteria. ROC-AUC passes by only 0.001; the test set has 141 churners, so the intervals are wide |
| Biggest caveat | The dataset is old and probably partly simulated, so the results show the method, not real-world performance |

## 2. Problem framing and success criteria

**Goal.** Predict which customers will churn so retention can intervene.

| Item | Definition |
|---|---|
| Unit | One row per customer; a snapshot with no date column |
| Churn | `class` = 1 (707 of 5,000 customers) |
| Horizon | Not stated in the source; assumed "next billing period" |
| Action | Offer or call the customers the model flags |
| Output | A calibrated churn probability, a yes/no decision (make an offer) and up to three reasons |

**Metrics, and why.**

| Role | Metric | Why |
|---|---|---|
| Primary | PR-AUC (average precision) | Only 14.1% of customers churn; PR-AUC focuses on how well the rare class is found, and a no-skill model scores the churn rate (0.141), so gains are easy to read. ROC-AUC looks flattering on imbalanced data. |
| Secondary | ROC-AUC, recall at the chosen threshold, recall at 90% precision, F1 | Ranking quality, and the quality of the actual decision |
| Probability quality | Brier score, log loss, reliability curve | The probability feeds a cost calculation, so it must be trustworthy, not only well ranked |
| Business | Expected retention value | Chooses the decision threshold in money terms, not by F1 alone |

**Initial targets** (set from a default-settings experiment, see section 6.5): ROC-AUC >= 0.92, PR-AUC >= 0.85, recall >= 0.75 at the cost-optimal threshold, inference p95 latency < 100 ms. A model also had to beat the logistic regression baseline on PR-AUC.

## 3. Data

| Property | Value |
|---|---|
| Source | Orange/BigML telecom churn, OpenML ID 40701; licence "public" on OpenML; origin loosely documented |
| Size | 5,000 customers, 20 columns plus the target |
| Target | 707 churned (14.1%), 4,293 stayed |
| Identifier | `phone_number` (unique 0-4,999, behaves like a row index): dropped, never a feature |
| Categorical (4) | `state` (51 anonymous codes), `area_code` (408 / 415 / 510), `international_plan`, `voice_mail_plan` |
| Numeric (15) | `account_length`, `number_vmail_messages`, `number_customer_service_calls`, and minutes, calls and charge for day, evening, night and international |
| Quality | No missing values, no duplicates |
| Redundancy | Each `total_*_charge` is a fixed rate times its `total_*_minutes` (correlation 1.00) |
| Not available | Dated tenure, contract type, billing history, customer value, demographics, timestamps |

**What this implies.** All predictors are already numeric or low-cardinality, so the work is mostly feature engineering and the `state` encoding, not cleaning. The signal is non-linear and interaction-driven, which is why a linear model underperforms. With 707 churners, hold-outs must be large enough to contain enough of them. There are no protected attributes, so a protected-group fairness audit is not possible, and no customer-value column, so the business calculation rests on stated assumptions.

**Why this dataset.** The same experiment run on the 7,043-row Telco file showed no advantage for boosting (logistic regression and CatBoost tied), so it would not have exercised a model-selection decision. On this dataset boosting wins clearly.

## 4. Principles that shaped the process

1. **Split first, lock the test set.** The data is split before any target-based analysis; the test split is touched once, at the end, by one module that refuses a second run.
2. **Fit only inside cross-validation folds.** Anything learned from labels (encoders, scalers, calibrators, thresholds, hyperparameters) is learned without the rows it is later scored on.
3. **Fix the pass criteria before looking.** The acceptance thresholds were committed before any test-set code existed, and were not changed afterwards.
4. **The simplest thing that works, with evidence.** Each added component (class weights, oversampling, a tuned search, a bigger model) had to earn its place against a baseline; several did not, and were dropped.
5. **Report uncertainty.** Cross-validation spreads, bootstrap confidence intervals and per-segment intervals accompany the point estimates.
6. **One code path for training and serving.** The same feature pipeline, calibrator and reasons logic are packaged into the served model, and the packaged model is checked against the local pipeline.
7. **Reproducible by construction.** Each stage is a command that reads and writes files; parameters live in [`configs/params.yaml`](../configs/params.yaml); every MLflow run logs the git commit and a hash of the data.

## 5. Pipeline overview

```mermaid
flowchart LR
  A[OpenML data] --> B[Validate and clean]
  B --> C[Stratified 80/20 split]
  C --> D[EDA on train only]
  D --> E[Feature pipeline]
  E --> F[Baselines and model choice]
  F --> G[Optuna tuning]
  G --> H[Calibration and threshold]
  H --> I[One-time test evaluation and gate]
  H --> J[SHAP reasons]
  I --> K[MLflow model package]
  J --> K
  K --> L[FastAPI, Docker, load test]
```

| Stage | Command | Output | Report |
|---|---|---|---|
| Validate and clean | `make data` | `data/raw`, `data/interim`, validation report | [`data_contract.md`](data_contract.md) |
| Split | `make split` | `data/processed/train.csv`, `test.csv` | this document, 6.2 |
| EDA | notebook | profile and findings | [`reports/eda/findings.md`](../reports/eda/findings.md) |
| Baselines and model choice | `make train` | MLflow runs | [`reports/baselines.md`](../reports/baselines.md) |
| Tuning | `make tune` | `reports/tuning/best_params.json` | [`reports/tuning.md`](../reports/tuning.md) |
| Calibration and threshold | `make calibrate` | `models/*.joblib`, `reports/calibration/` | [`reports/calibration.md`](../reports/calibration.md) |
| Final evaluation | `make evaluate`, `make gate` | `reports/evaluation/` | [`reports/final_evaluation.md`](../reports/final_evaluation.md) |
| Explanations | `make explain` | SHAP plots, example reasons | [`reports/explainability.md`](../reports/explainability.md) |
| Package and serve | `make package`, `make serve`, `make docker-build` | registered model, image | [`serving.md`](serving.md) |
| Load test | `make loadtest` | latency curve | [`reports/load_test.md`](../reports/load_test.md) |

## 6. Stage by stage

### 6.1 Validation and cleaning

- `phone_number` is dropped. `state` and `area_code` are cast to categorical strings.
- A schema (pandera) checks the exact column set, types and ranges: service calls 0-9, plan flags 0/1, state 0-50, area code in {408, 415, 510}, non-negative minutes, calls and charges, account length at least 1, target in {0, 1}, no missing values, no duplicate rows.
- A leakage check fails the run if an integer or text feature is unique per row (an identifier) or if any single feature separates the target perfectly. On the real data it passes; with `phone_number` kept it fails, as it should.
- The raw download is never edited; the cleaned frame goes to `data/interim`.

### 6.2 Split and cross-validation scheme

| Item | Choice | Reason |
|---|---|---|
| Train/test | Stratified 80/20, seed 42: 4,000 train (566 churners), 1,000 test (141 churners) | A 70/15/15 split would leave only about 106 churners in each hold-out, too few to evaluate on |
| Model comparison | Repeated stratified 5-fold, 3 repeats (15 fits), same folds for every candidate | Small positive class; repeats stabilise estimates; shared folds make candidates comparable |
| Tuning | Stratified 5-fold, 1 repeat per trial | Three times cheaper per trial than the 15-fit CV; the best trial is re-scored with the full 15-fit CV |
| Calibration and threshold | Out-of-fold predictions from the 15-fit CV | Every training row is predicted only by models that did not see it |

The test split is written once. Only `evaluate.py` is allowed to read it, and a test checks that no other module does.

### 6.3 Exploratory analysis and what it decided

EDA that looks at the target ran on the **training split only**; data-quality checks used the full file. ([`reports/eda/findings.md`](../reports/eda/findings.md))

| Finding (training split) | Decision it drove |
|---|---|
| International plan: 42.4% churn with the plan vs 11.2% without (chi-square p = 3e-61) | Keep as a core feature |
| Service calls: about 11% for 0-3 calls, then 43.7% (4), 57.1% (5), 67.9% (6); pooled 4+ is 50.0% | Add a `high_service_calls` flag (4 or more) |
| Day minutes: not monotone; churn 11.6% / 8.4% / 22.5% across tertiles, and the jump sits in the top quartile, mostly without voicemail (36.5% vs 6.0%) | Add a `heavy_day_no_voicemail` flag |
| Each charge column duplicates its minutes column (r = 1.00; VIF up to 1e7) | Drop the four `total_*_charge` columns after computing `total_charge` |
| `area_code`: no signal (p = 0.81) | Keep it in the pipeline (CatBoost handles it for free); the drop can be tested later |
| `state`: weak and noisy; the top rate is inside the range expected by chance for 51 groups | Treat as a regularised categorical (CatBoost `cat_features`; rare levels grouped for the linear model) |
| `has_voicemail_usage` duplicates `voice_mail_plan` except in one row; `account_length` shows no class separation | Drop both (planned features that the data did not support) |
| Minutes can be 0 | Guard every minutes-per-call ratio against zero calls |
| 14.1% churn; each CV fold holds about 113 churners | Compare class weights and oversampling rather than assume them |

### 6.4 Features

A single, stateless pipeline ([`src/churn/features.py`](../src/churn/features.py)) is shared by training and serving. It cannot leak between train and test because it learns nothing from labels. It produces **25 features**:

| Group | Features |
|---|---|
| Categorical (2) | `state`, `area_code` |
| Flags (4) | `international_plan`, `voice_mail_plan`, `high_service_calls`, `heavy_day_no_voicemail` (day minutes of 215 or more without a voicemail plan, about the top quartile; on the training split these customers churn at 35.6% vs 9.2% for the rest) |
| Counts and usage (19) | `account_length`, `number_vmail_messages`, `number_customer_service_calls`, minutes and calls for each of day, evening, night and international (8), and the derived `total_minutes`, `total_calls`, `total_charge` (a monthly-revenue proxy, also used by the cost model), `avg_day_call_length`, `avg_eve_call_length`, `avg_night_call_length`, `intl_minutes_per_call`, `day_minutes_share` |

Two variants of the pipeline exist: one for CatBoost (categoricals stay as strings and are passed through `cat_features`) and one for logistic regression (one-hot encoding with rare levels below 2% grouped, standard scaling, 51 columns).

### 6.5 Model selection

**Step A: which family?** A default-settings experiment (stratified 5-fold, same folds) compared logistic regression with three boosted models:

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Logistic regression | 0.465 | 0.823 |
| LightGBM | 0.886 | 0.926 |
| XGBoost | 0.881 | 0.925 |
| CatBoost | 0.887 | 0.925 |

All boosted models beat logistic regression by about +0.42 PR-AUC, far outside the fold spread (about 0.02); the three boosters tie. **CatBoost was chosen as the single boosted model** because it handles the 51-level `state` natively and keeps one model and one pipeline to train, test and serve. It trains more slowly than LightGBM for the same accuracy, which was accepted. LightGBM and XGBoost were not carried forward. Logistic regression stays as the interpretable baseline.

**Step B: how to handle the 14.1% imbalance?** Three CatBoost variants were scored with the repeated 15-fit CV on the training split, next to the baselines ([`reports/baselines.md`](../reports/baselines.md)):

| Variant | CV PR-AUC | std | CV ROC-AUC | Train-vs-CV PR-AUC gap |
|---|---|---|---|---|
| Dummy (class prior) | 0.1415 | 0.0005 | 0.500 | 0.000 |
| Logistic regression (balanced weights, C by inner CV) | 0.5347 | 0.0239 | 0.8745 | 0.024 |
| **CatBoost, plain** | **0.8994** | 0.0256 | 0.9244 | 0.097 |
| CatBoost, class-weighted | 0.8990 | 0.0242 | 0.9255 | 0.101 |
| CatBoost, SMOTENC inside CV | 0.8975 | 0.0221 | 0.9260 | 0.099 |

**Decision: plain CatBoost, with no class weights and no resampling.** The three tie (differences of 0.0004 and 0.0019 against a spread of 0.022). Weights also inflate predicted probabilities, which the cost calculation would then have to undo, and oversampling adds synthetic data and a sampler to a pipeline that does not need them. Imbalance is handled where it matters, at the decision threshold.

### 6.6 Hyperparameter selection

**Method.** Optuna with a TPE sampler (10 random start trials, then guided; seed 42) and a median pruner. Each trial is scored by PR-AUC with stratified 5-fold CV on the training split; each fold's running mean is reported so clearly bad trials can be pruned. The best parameters are then re-scored with the full 15-fit CV, so the result compares directly with the baseline. Every trial is a nested MLflow run.

| Parameter | Search range | Why |
|---|---|---|
| `depth` | 4 to 8 | Brackets CatBoost's default depth of 6 |
| `learning_rate` | 0.02 to 0.3 (log scale) | A wide standard span; interacts with the number of trees |
| `l2_leaf_reg` | 1 to 30 (log scale) | Reaches well above CatBoost's default of 3, to allow stronger regularisation, because the baseline overfit (train-vs-CV gap 0.10) |
| `iterations` | 200 to 800, steps of 100 | Tuned directly (see below) |

**Choices and reasons.**
- **30 trials, not the 100 to 200 first planned.** With four parameters, most of the gain arrives early; each trial costs about 80 seconds on CPU (the run took 42 minutes), and the landscape turned out flat, so more trials would mostly fit noise.
- **`iterations` is tuned directly, with no early stopping.** Early stopping on the fold being scored would make the CV score optimistic.
- **Class weights are not tuned** (section 6.5).
- Other CatBoost settings stay at their defaults, with seed 42 and `cat_features` passed at fit time.

**Result** ([`reports/tuning.md`](../reports/tuning.md)). Best parameters: `depth` 5, `learning_rate` 0.124, `l2_leaf_reg` 17.4, `iterations` 200.

| | Baseline CatBoost | Tuned CatBoost |
|---|---|---|
| CV PR-AUC (15 folds) | 0.8994 +/- 0.0256 | 0.9016 +/- 0.0237 |
| CV ROC-AUC | 0.9244 +/- 0.0229 | 0.9278 +/- 0.0197 |
| Train-vs-CV PR-AUC gap | 0.097 | 0.070 |
| Iterations | 1,000 | 200 |

All 30 trials scored between 0.8989 and 0.9030, and none was pruned. **Tuning did not improve accuracy in any meaningful way** (+0.002 PR-AUC against a spread of 0.024), but it reduced overfitting and produced a model one fifth the size, so training and prediction are about five times faster. The search score of 0.903 is the best of 30 noisy results and is optimistic; the 15-fold re-score is the figure quoted.

### 6.7 Calibration

CatBoost's probabilities feed a cost calculation, so they must be trustworthy. Out-of-fold probabilities from the tuned model (5 folds x 3 repeats, averaged) were used to choose between three calibrators, each scored by a further 5-fold cross-fit so that no row is calibrated by a fit that saw it:

| Calibrator | Brier | Log loss |
|---|---|---|
| none | 0.02046 | 0.10523 |
| sigmoid (Platt) | 0.02009 | 0.10230 |
| **isotonic** | **0.01941** | **0.10022** |

Isotonic wins (lowest Brier) and is used. The gain is small (Brier -5%) because the raw probabilities were already close to calibrated, which is a side benefit of not using class weights. The final model is then fitted on the whole training split and the isotonic calibrator, fitted on the out-of-fold probabilities, is applied to its output.

### 6.8 Decision threshold

The threshold is chosen in money terms.

- **Value of an offer.** Flagging a customer costs the offer. A flagged churner is saved with the acceptance probability and is then worth their customer value (CLV). CLV is monthly revenue (the sum of the four charges) times the months the customer would remain.
- **Assumptions, not data.** The dataset has no customer-value column, so three numbers were set by the project owner and are recorded in `params.yaml`: 12 remaining months (average CLV about 715), 30% offer acceptance, offer cost 50.
- **Break-even.** Flagging pays off when churn probability x acceptance x CLV exceeds the offer cost: 50 / (0.30 x 715) = **0.233** for an average customer. This is the optimal cutoff when probabilities are calibrated.
- **Choosing the threshold.** Total realised value is computed over a grid of thresholds on the out-of-fold calibrated probabilities. The curve turned out almost flat from 0.05 to 0.75 (92,499 to 92,549), because the calibrated probabilities are nearly two-valued (clusters near 0.02, 0.23 and 0.97). The exact maximum is therefore noise, so the rule is: among thresholds within 0.5% of the best value, take the one closest to the break-even. Result: **0.23**.
- **Effect.** On the out-of-fold training predictions it flags 12.25% of customers with 99.6% precision and 86.2% recall; flagging everyone would lose 66,439 and flagging nobody earns 0. The cost assumptions shift the break-even but change very little who is flagged.

### 6.9 Final evaluation

**Protocol.** After everything above was fixed, the test split (1,000 customers, 141 churners) was read once. Nothing was re-fitted or re-picked on it. Intervals are 95% bootstrap intervals (1,000 resamples). The pass criteria were committed before any test-set code existed ([`reports/final_evaluation.md`](../reports/final_evaluation.md)).

| Criterion (fixed in advance) | Required | Result | 95% interval | |
|---|---|---|---|---|
| PR-AUC (raw score) | >= 0.85 | **0.8999** | 0.854 - 0.941 | pass |
| ROC-AUC (raw score) | >= 0.92 | **0.9211** | 0.881 - 0.956 | pass, thin margin |
| Recall at threshold 0.23 | >= 0.75 | **0.8582** | 0.799 - 0.912 | pass |
| PR-AUC vs logistic regression | > 0.5427 | **0.8999** | gain +0.357 (0.284 - 0.436) | pass |

**Decision quality at 0.23:** 121 true positives, 1 false positive, 20 false negatives, 858 true negatives; precision 0.992, recall 0.858, F1 0.920, lift in the top decile 7.1, retention value about 22.7 per customer. Calibrated probabilities: Brier 0.0197.

**Consistency.** The test results sit inside the cross-validation spread (PR-AUC 0.9016 in CV vs 0.8999 on test; recall 0.862 vs 0.858), so tuning and threshold selection did not overfit the training folds.

**Segments** (recall of the decision, Wilson 95% intervals; there are no protected attributes, so this is a segment check, not a fairness audit). The model catches every churner with an international plan or four or more service calls, and misses most among customers with 2-3 service calls (recall 0.73) and without an international plan (0.81). No segment collapses, but most groups have fewer than 50 churners, so differences between them are not significant.

**Honest reading.** ROC-AUC clears its target by 0.001 and its interval reaches 0.88: with 141 churners the test set cannot show that the true value is above 0.92. PR-AUC and recall have clear margins.

### 6.10 Explanations

- **Global.** Exact TreeSHAP values on the training split. The leading drivers (mean absolute SHAP, log-odds) are `total_charge` 0.83, `international_plan` 0.38, `number_customer_service_calls` 0.29, `total_intl_calls` 0.17 and `voice_mail_plan` 0.14, in line with the EDA. ([`reports/explainability.md`](../reports/explainability.md))
- **Per customer.** The reasons are the up to three features raising that customer's risk by at least 0.1 log-odds (about +10% on the odds of churn), written as `feature=value`; customers with no clear driver get none. Without the cutoff, customers at a 2% churn probability received noise such as `total_night_calls=123`.
- **Caution.** Reasons describe what raises the model's risk estimate, not what causes churn. They should be read with the probability and the decision.

### 6.11 Productionisation

- **One packaged model.** The feature pipeline, CatBoost, calibrator, threshold and reasons logic are saved as a single MLflow pyfunc model whose `predict()` returns `churn_probability`, `decision` and `reason_1..3`. Registration is refused unless the test-set gate passes, and the registered model must reproduce the local pipeline on 200 customers.
- **A lean serving module.** The served code imports only what scoring needs, so the Docker image carries no training libraries.
- **API.** FastAPI with `POST /predict`, `POST /predict/batch` (1 to 1,000 customers), `GET /health` and `GET /model-info`. Requests are validated against the data contract; extra fields such as `phone_number` are rejected.
- **Image.** A non-root image of about 330 MB, 4 worker processes by default. It is published to GitHub Container Registry by a workflow that retrains the model from source on a version tag, checks the retrained calibration against the committed one, and smoke-tests the container before pushing. A retrained model produced identical predictions to the original on 1,500 customers.
- **Load test.** The latency target is met at light load and not at heavy load: with 4 workers, p95 is 69-77 ms with 1-3 concurrent users, 100 ms with 5 and 160 ms with 10, with no failed requests, on a laptop that also ran the load generator ([`reports/load_test.md`](../reports/load_test.md)).

## 7. Decision log

| # | Decision | Alternatives considered | Reason | Where |
|---|---|---|---|---|
| 1 | Use the Orange/BigML churn data | Telco churn data (7,043 rows) | Boosting beats logistic regression here, but ties on Telco, so only this set tests a model-selection decision | `development_strategy.md` 1.2 |
| 2 | Stratified 80/20 split | 70/15/15 | Hold-outs of 15% would hold about 106 churners | 6.2 |
| 3 | PR-AUC as the primary metric | ROC-AUC, F1 | 14.1% positives; focuses on the rare class | section 2 |
| 4 | CatBoost as the only boosted model | LightGBM, XGBoost | The three tie; CatBoost handles `state` natively and keeps one pipeline | 6.5 |
| 5 | Drop `phone_number` and the four charge columns | Keep them | Identifier; charges duplicate minutes (r = 1.00) | 6.1, 6.3 |
| 6 | Drop `account_length` buckets and `has_voicemail_usage`; add `heavy_day_no_voicemail` | Spec's original feature list | EDA: no separation / duplicate / strong top-quartile effect | 6.3, 6.4 |
| 7 | Plain CatBoost, no class weights or SMOTE | Weights (planned primary), SMOTENC | All tied; weights distort probabilities; fewer moving parts | 6.5 |
| 8 | 30 tuning trials | 100 to 200 (planned) | Flat landscape, about 80 s per trial | 6.6 |
| 9 | Tune `iterations` directly | Early stopping (planned) | Early stopping on the scored fold biases CV | 6.6 |
| 10 | Isotonic calibration | None, sigmoid | Lowest cross-fitted Brier | 6.7 |
| 11 | Threshold: near-best value, closest to break-even | Pure argmax | Value curve is flat, so the maximum is noise | 6.8 |
| 12 | Business assumptions: 12 months, 30%, cost 50 | Other values | The data has no customer value; owner-chosen, stated as assumptions | 6.8 |
| 13 | Pass criteria committed before the test run | Decide after seeing results | Prevents moving the goalposts | 6.9 |
| 14 | Drop DVC for v1 | Keep it | About 50 extra packages and a Windows path workaround for two fast stages; Makefile covers the order | `project_status.md` |
| 15 | Split the served model module from packaging | One module | Loading the model imported training libraries | 6.11 |
| 16 | `mlflow-skinny` and 4 workers in the image | Full MLflow, 2 workers | Smaller image, faster start; 4 workers gave lower latency at moderate load | 6.11 |
| 17 | Build the published image in CI from source | Push a locally built image | No credentials to handle; the retrained model was verified identical | 6.11 |

## 8. How overfitting and leakage were guarded

| Risk | Guard |
|---|---|
| Identifier or target leakage | `phone_number` dropped; schema is strict; leakage check fails the run |
| Test-set influence on decisions | Split before EDA; EDA target statistics on train only; test read once by one module, with a second run refused and a test that no other module reads it |
| Information leaking through preprocessing | Stateless feature pipeline; all fitting inside CV folds; SMOTENC applied only to a fold's training part |
| Overfitting by tuning | Tuning on CV only; best parameters re-scored with a different, fuller CV; test result compared with the CV estimate |
| Optimistic calibration or threshold | Out-of-fold predictions; cross-fitted calibrators; one threshold parameter, chosen on a flat curve |
| Moving the goalposts | Criteria committed before the test run; a miss would have been reported, not re-tuned |
| Unreliable comparisons | Shared folds, repeated CV, standard deviations reported, and ties declared as ties |
| Training/serving mismatch | One feature pipeline and one reasons function; packaged model checked against the local pipeline; clean-clone retraining reproduced identical predictions |

## 9. Limitations and risks

- **The dataset is old and probably partly simulated.** Precision near 1.0 at 86% recall is unlikely on real operator data; the model separates churners more cleanly than real behaviour would. Treat the results as a demonstration of the method.
- **The test set is small.** With 141 churners the intervals are wide, and the ROC-AUC pass (0.921 against 0.92) is within the noise.
- **The business numbers are assumptions.** Lifetime, acceptance rate and offer cost are not in the data; the threshold would move with them (though little here, because the probabilities are nearly two-valued).
- **A static snapshot.** No time-based split is possible, so drift and decay over time are untested.
- **No protected attributes.** A protected-group fairness audit was not possible; only segment error analysis was done.
- **About 14% of churners (around 78 in training) look like stayers** on the available features and are not catchable.
- **Reasons are not causes.** They describe the model, and unflagged customers can still receive reasons if they pass the 0.1 cutoff.
- **Latency.** The p95 target is met at about 18 requests per second or less on a laptop, not at 50.
- **Not compared.** Neural networks, other encoders for `state`, and a paired statistical comparison of the CatBoost variants were not tried; a real difference below about 0.005 PR-AUC between the variants cannot be excluded.

## 10. What comes next

- **Phase 2 (planned):** a short Azure ML demo of the same pipeline as a pipeline job, a registered model and a managed endpoint with a blue/green rollout, then teardown ([`Azure_production_plan.md`](Azure_production_plan.md)).
- **Phase 3 (optional):** batch scoring, drift monitoring and a retraining loop.
- **Model and serving improvements:** compute SHAP reasons only for customers above the threshold (about 8 ms saved on most requests, at the cost of empty reasons for the rest), speed up single-row feature engineering, and measure latency on a dedicated machine.
- **If real data arrives:** repeat the leakage check, the split, the calibration and the threshold; expect the probabilities to be less two-valued and the threshold to matter more.

## 11. Reproducing the results

From a fresh clone (Python 3.11, GNU Make):

```bash
python -m venv .venv
make setup
make quickstart        # data, split, calibrate, package
make serve             # API on http://127.0.0.1:8000
```

`make quickstart` retrains the final model from the committed tuned parameters. The full set of stages, including `make train` (baselines), `make tune` and `make evaluate`, is listed in section 5; `make evaluate` refuses to run again because the committed test-set result exists. On Linux or macOS add `PYTHON=.venv/bin/python` to the `make` commands. Results are logged to MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`), each run tagged with the git commit and a hash of the data.

## 12. Glossary

| Term | Meaning |
|---|---|
| PR-AUC | Area under the precision-recall curve (average precision); how well the rare class is found. A no-skill model scores the churn rate, 0.141 here |
| ROC-AUC | Probability that a random churner is ranked above a random stayer; 0.5 is chance |
| Recall / precision | Share of churners caught / share of flagged customers who really churn |
| Brier score | Mean squared error of the predicted probabilities; lower is better |
| Calibration | Making a predicted 20% mean about 20% of such customers churn; isotonic is a flexible step-function fit |
| Out-of-fold (OOF) | A prediction made by a model that did not train on that row |
| Cross-validation (CV) | Repeatedly training on part of the training data and scoring on the held-out part |
| Bootstrap interval | A range from re-sampling the test customers many times; shows how much the result could vary |
| SHAP | A way to split a prediction into each feature's contribution, in log-odds |
| CLV | Customer lifetime value: here monthly revenue times assumed remaining months |
| Break-even probability | The churn probability above which an offer is expected to pay for itself |
