# Assignment Report — Network Intrusion Detection

---

**Course:** Advanced Python (ICS0019)

**Team members:** Arseniy Savustyan, Renee Žugov

**Date:** 25.05.2026

Repository link: https://github.com/ArseniyS2/Project-2-ML/tree/main

---

## 1. Approach

### 1.1 Strategy Overview

Our strategy was to focus on improving detection of the two rarest and most critical attack classes - R2L and U2R - since these are where the baseline Random Forest model fails almost completely. We identified two main problems: the severe class imbalance in the training data (U2R has only 52 samples vs 67,343 Normal) and the fact that R2L/U2R attacks share many surface-level features with normal traffic. We decided to tackle this with a combination of SMOTE oversampling, gradient boosting (XGBoost), custom sample weights, and targeted feature engineering designed to expose the subtle differences between R2L/U2R and Normal connections. To compare against the boosted-tree approach, we also added a tuned Decision Tree and an MLPClassifier neural-network experiment.

### 1.2 Preprocessing

- **Feature engineering:** We created 6 new features to help the model distinguish rare attack types from normal traffic: `bytes_ratio` (src_bytes / dst_bytes, since R2L attacks often show unusual byte transfer patterns), `log_src_bytes` and `log_dst_bytes` (log-scaled byte counts to reduce skew caused by large DoS packets), `srv_count_ratio` (ratio of service count to total connection count), `same_diff_rate` (difference between same-service and different-service rates to capture asymmetric connection patterns), and `host_error_sum` (combined host-level error rates as a general anomaly indicator).
- **Feature selection:** We dropped `num_outbound_cmds` (constant zero across all records, as noted in the assignment) and the `level` column (not a predictive feature). No further features were removed — we found that even features with low importance in Random Forest sometimes contributed to XGBoost's ability to detect rare classes.
- **Scaling:** None applied. XGBoost is a tree-based algorithm and is invariant to feature scaling, so standardization or normalization would have no effect.
- **Other:** Categorical features (`protocol_type`, `service`, `flag`) were label-encoded as integers using scikit-learn's LabelEncoder, fitted on the combined train+test set to ensure consistent encoding.

### 1.3 Class Imbalance Handling

- **Method used:** SMOTE (Synthetic Minority Over-sampling Technique) combined with per-class sample weights during training.
- **Parameters:** SMOTE with `k_neighbors=3` (reduced from default 5 because U2R has only 52 training samples - using k=5 risks failure when a class has too few examples). On top of SMOTE, we applied additional sample weights during XGBoost training: Normal=1, DoS=1, Probe=3, R2L=10, U2R=20.
- **Effect on training set distribution:** After SMOTE, all five classes were balanced at 67,343 samples each (matching the size of the largest class, Normal). The sample weights then further amplified the model's sensitivity to rare classes during gradient boosting.

---

## 2. Experiments

**Total number of experiments:** 4

#### Experiment 1: Baseline Random Forest

- **Algorithm:** Random Forest with default scikit-learn parameters (`n_estimators=100`, no class balancing)
- **What changed from baseline:** Nothing - this is our own baseline run to establish the starting point and confirm the results described in the assignment guidebook.
- **Macro F1 (CV):** N/A (not run for baseline)
- **Macro F1 (test):** 0.5009
- **Observation:** The model achieves reasonable accuracy on Normal and DoS traffic but is nearly blind to R2L (F1 = 0.02) and U2R (F1 = 0.11). R2L recall is 0.01 - only about 1% of R2L attacks are detected. This confirms that class imbalance is the main problem, not the algorithm itself. The model defaults to predicting the majority class because it never gets penalised for ignoring rare attacks.

#### Experiment 2: XGBoost + SMOTE + Sample Weights + Feature Engineering

- **Algorithm:** XGBoost (`n_estimators=300`, `max_depth=8`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=3`, `gamma=0.1`)
- **What changed:** Four changes applied simultaneously: (1) switched from Random Forest to XGBoost (gradient boosting trains trees sequentially, focusing each new tree on previous errors), (2) applied SMOTE with k=3 to balance all classes to equal size, (3) added sample weights to further emphasize rare classes during training, (4) engineered 6 new features targeting R2L/U2R detection.
- **Macro F1 (CV):** 0.9465 ± 0.0194
- **Macro F1 (test):** 0.6521
- **Observation:** Major improvements across the board. U2R F1 jumped from 0.11 to 0.48 (4× improvement), R2L F1 from 0.02 to 0.28 (14× improvement), and Probe from 0.73 to 0.80. The model now detects roughly 37% of U2R and 16% of R2L attacks, compared to almost none before. The large CV-to-test gap (0.95 vs 0.65) is expected - the test set contains attack types not present in training data, and SMOTE-generated samples within CV folds are interpolations of limited real samples.

#### Experiment 3: Tuned Decision Tree

- **Algorithm:** Decision Tree (`class_weight='balanced'`, `max_depth=20`, `min_samples_split=20`, `min_samples_leaf=20`)
- **What changed:** The tree uses class balancing and stronger regularisation to reduce overfitting.
- **Macro F1 (CV):** N/A
- **Macro F1 (test):** 0.6013
- **Observation:** The tuned Decision Tree improved clearly over the baseline Random Forest and was especially better on R2L and U2R, but it still lagged behind the boosted-tree model. It remained more sensitive to hyperparameter choices and did not generalise as well as XGBoost.

#### Experiment 4: Neural Network (MLPClassifier)

- **Algorithm:** MLPClassifier wrapped in a pipeline with `StandardScaler` and `hidden_layer_sizes=(128, 64)`, `activation='relu'`, `solver='adam'`, `alpha=1e-4`, `batch_size=256`, `learning_rate_init=1e-3`, `early_stopping=False`, `max_iter=300`
- **What changed:** Added a multi-layer neural network experiment to test whether a non-linear model can capture patterns missed by tree-based methods.
- **Macro F1 (CV):** N/A
- **Macro F1 (test):** 0.5572
- **Observation:** The neural network required scaling and trained without early stopping. It performed reasonably on DoS and U2R, but it struggled badly on R2L. In this tabular setting, the MLP was less effective than the tuned tree-based approaches.


### Experiments Summary

| # | Description | Algorithm | Imbalance Handling | Macro F1 (CV) | Macro F1 (test) |
|---|-------------|-----------|-------------------|---------------|-----------------|
| 1 | Baseline | Random Forest (default) | None | N/A | 0.5009 |
| 2 | Optimized model | XGBoost (tuned) | SMOTE (k=3) + sample weights | 0.9465 ± 0.0194 | 0.6521 |
| 3 | Comparison baseline | Decision Tree (tuned) | `class_weight='balanced'` | N/A | 0.6013 |
| 4 | Neural network comparison | MLPClassifier + StandardScaler | None | N/A | 0.5572 |

---

## 3. Final Results

### 3.1 Best Model

- **Algorithm:** XGBoost
- **Key parameters:** `n_estimators=300`, `max_depth=8`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=3`, `gamma=0.1`
- **Imbalance handling:** SMOTE (`k_neighbors=3`) plus custom sample weights
- **Feature engineering:** `bytes_ratio`, `log_src_bytes`, `log_dst_bytes`, `srv_count_ratio`, `same_diff_rate`, `host_error_sum`

### 3.2 Final Macro F1-Score

| Metric | Score |
|--------|-------|
| **Macro F1 (test)** | 0.6521 |
| Macro F1 (CV) | 0.9465 ± 0.0194 |

### 3.3 Classification Report

| Category | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| Normal | 0.6938 | 0.9704 | 0.8091 | 9711 |
| DoS | 0.9634 | 0.8046 | 0.8768 | 7460 |
| Probe | 0.8282 | 0.7385 | 0.7808 | 2421 |
| R2L | 0.9887 | 0.1823 | 0.3079 | 2885 |
| U2R | 0.6500 | 0.3881 | 0.4860 | 67 |

### 3.4 Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## 4. Cross-Validation vs. Test Score

- **CV macro F1:** 0.9465 ± 0.0194
- **Test macro F1:** 0.6521
- **Gap:** +0.2943 (CV higher than test)

**Analysis:** The gap between cross-validation and test performance is large but expected for two specific reasons. First, the KDDTest+ dataset deliberately contains attack types that do not appear in the training set - this is by design to test whether the model can detect novel attacks based on behavioral patterns rather than memorized signatures. Since our model never saw these attack variants during training or cross-validation, its test performance naturally drops. Second, SMOTE generates synthetic minority samples by interpolating between existing examples, and with only 52 U2R and 995 R2L training records, the synthetic samples lack diversity. Within CV folds, the model sees interpolations of the same small pool of real examples, inflating the CV score. On genuinely new test data with different attack patterns, this advantage disappears. The gap does not indicate problematic overfitting - it reflects the fundamental challenge of generalising to unseen attack types with limited minority class data.

---

## 5. What Worked and What Didn't

#### What had the biggest positive impact?

The combination of SMOTE and sample weights had the largest effect. SMOTE alone brought R2L detection from near-zero to measurable levels, and the additional sample weights (R2L=10×, U2R=20× Normal) pushed the model to treat misclassification of rare attacks as significantly more costly. U2R F1 improved from 0.11 to 0.48, representing a roughly 4× improvement. Switching from Random Forest to XGBoost also helped - gradient boosting's sequential tree training naturally focuses on hard-to-classify samples, which aligns well with the rare-class detection problem.

#### What surprisingly didn't help?

The simpler comparison models were useful baselines, but they did not beat the tuned XGBoost setup. The Decision Tree improved over the baseline but still lagged behind the boosted model, and the MLPClassifier performed especially poorly on R2L even though it handled DoS reasonably well. This suggests that for this tabular dataset, tree-based methods are a better fit than a neural network with the current amount of tuning.

#### What would you try with more time?

With more time, we would explore threshold tuning using `predict_proba()` -  lowering the decision threshold for R2L and U2R to trade some precision for higher recall, since missing a privilege escalation attack is far more dangerous than a false positive. We would also try SMOTETomek or SMOTEENN (hybrid methods that clean noisy synthetic samples after generation), a stacking ensemble combining XGBoost with an SVM sub-model specialised for Normal-vs-R2L discrimination, and more aggressive hyperparameter tuning with RandomizedSearchCV.

---

## Appendix: Environment

- **Hardware:** MacBook Pro (M1 Pro), RTX 2070 Super Windows 10
- **Python version:** 3.14
- **Key libraries:** scikit-learn, xgboost, imbalanced-learn, pandas, numpy, seaborn, matplotlib
- **Random seed:** 42
