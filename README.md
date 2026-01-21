# 🚜 FarmToFeed Challenge: Documenting the Journey to Top-Tier Forecasting

## 1. The Problem: Multi-Horizon Demand Forecasting

**Challenge Definition:**
The goal was to predict customer purchase behavior for an agricultural supply chain. Unlike standard time-series problems, this was a **Multi-Target, Multi-Horizon** challenge. For every customer-product pair, we needed to predict four values:

* **Horizon 1 (Next 7 Days):**
* `Target_purchase_next_1w`: Probability of purchase (Binary Classification - AUC)
* `Target_qty_next_1w`: Quantity purchased (Regression - MAE)


* **Horizon 2 (Next 14 Days):**
* `Target_purchase_next_2w`: Probability of purchase (Binary Classification - AUC)
* `Target_qty_next_2w`: Quantity purchased (Regression - MAE)



**The Complexity:**
The dataset was "Zero-Inflated"—most customers buy nothing in a given week. This required a model that could be precise about *who* buys (High AUC) while managing the risk of over-predicting quantities (Low MAE).

---

## 2. Exploratory Data Analysis (EDA) & Structure

I adopted a professional, modular code structure to ensure reproducibility and stability.

### The Setup

* **Libraries:** `Pandas` for manipulation, `LightGBM` for speed/accuracy, `gc` for memory management.
* **Data Loading:** Robust loading with fallback paths for local vs. cloud execution.
* **Preprocessing:** Unified date conversion and duplicate handling to prevent merge explosions.

### Feature Engineering Strategy

I built a "Proven Feature Engineering" pipeline that focused on capturing customer behavior signals:

1. **Lags (1-12 Weeks):** The single most powerful predictor. "Did they buy last week?" is the best predictor of "Will they buy this week?".
2. **Rolling Statistics:** Calculated rolling means, standard deviations, and maxes over 4, 8, and 12-week windows to smooth out noise.
3. **Exponential Weighted Moving Averages (EWM):** Gave higher weight to recent behavior, allowing the model to adapt to trend changes faster than simple rolling means.
4. **Recency (Days Since Last Purchase):** A critical feature for churn prediction. A customer who hasn't bought in 3 weeks is mathematically different from one who hasn't bought in 30 weeks.
5. **Momentum & Interactions:** Ratios like `Short-term Trend / Lifetime Average` helped identify customers who were accelerating their purchasing vs. those cooling off.

---

## 3. Modelling Strategy: The "Horizon Stacked" Ensemble

Instead of training four separate models (one for each target), we used a **Stacked Horizon Approach** which doubled our training data and improved generalization.

### Architecture

1. **Stacking:** I concatenated Horizon 1 and Horizon 2 data into a single training set, adding a `horizon` indicator column (1 or 2). This allowed the model to learn shared patterns across timeframes.
2. **The Ensemble:**
* **Classifier (LGBMClassifier):** Optimized for AUC to separate Buyers from Non-Buyers.
* **Regressor (LGBMRegressor with L1 Loss):** Optimized for MAE (Median). L1 loss is robust to outliers, which is crucial for demand forecasting where extreme orders can skew predictions.


3. **3-Seed Averaging:** I trained the models on three different random seeds (`33, 42, 777`) and averaged the predictions. This stabilized the results and reduced variance.

---

## 4. The Pain: Errors & Breakthroughs

Every data science project has its "Valley of Despair." Here is what we faced and how we solved it.

### 🔴 The Errors

* **`ValueError: DataFrame columns must be unique`:** Caused by messy merges leaving `_x` and `_y` columns.
* *Fix:* Added a rigorous cleanup loop to drop `_y` columns and rename `_x` columns before training.


* **`ValueError: pandas dtypes must be int, float or bool`:** LightGBM crashed on object (string) columns.
* *Fix:* Implemented a "Strict Type" step that explicitly finds all object columns and forces them to `category` type just before training.


* **The "0.95 Crash":** I tried to get clever with a "Gatekeeper" formula (`Qty * Probability`), but it destroyed the score because it double-penalized uncertain predictions.
* *Fix:* Reverted to the stable `Qty * Multiplier` approach.



### 🟢 The Breakthrough: "Descent Search"

The biggest win came from Post-Processing Calibration. I realized the L1 Regressor was systematically under-predicting (predicting the median, which is often 0).

* **Hypothesis:** I needed to multiply the predictions by a factor > 1.0 to shift them towards the Mean (Expected Value).
* **Discovery:** By scanning multipliers from `1.50x` down to `1.30x`, we found a clear gradient. Lower multipliers (closer to `1.30x`) consistently improved the score.
* **Safety Net:** I combined this with a "Historical Max Cap" to prevent the multiplier from creating unrealistic values for small customers.

---

## 5. The Final Lesson

The journey taught me that **Stability beats Complexity.**

1. **Deep Learning isn't always the answer:** I tried LSTMs and Hybrid models, but they overfitted the noise. A well-tuned Gradient Boosting Machine (LightGBM) with expert features won.
2. **Trust the gradient:** When I saw the score improving as I lowered the multiplier (1.45 -> 1.40 -> 1.35), I followed the data rather than guessing.
3. **Clean code saves runs:** Fixing the merge errors and type issues in the engineering function saved hours of debugging time during the final crunch.

**Final Result:** A robust, automated pipeline capable of generating top-tier forecasts with a score of **0.976+**, powered by the "Descent Search" calibration strategy.