# Bank Term Deposit Prediction

**Author:** Michal Balogh
**Email:** xbaloghm1@stuba.sk
**Date:** October 2025

---

## Overview

This project analyzes a bank marketing dataset to predict whether a client will subscribe to a term deposit. The goal was to explore different preprocessing techniques, understand the data through exploratory analysis, and compare various machine learning models - from simple logistic regression to deep neural networks.

I worked on this as part of my coursework, and it gave me hands-on experience with imbalanced datasets, feature engineering, and regularization techniques like dropout and early stopping.

---

## Dataset

The dataset contains **13,140 records** with **21 features** about clients from a Portuguese bank's marketing campaign. The target variable is `subscribed` (yes/no), making this a **binary classification problem**.

### Feature Types:
- **Numeric (10):** age, duration, campaign, pdays, previous, emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed
- **Binary Categorical (4):** default, housing, loan, subscribed (target)
- **Nominal Categorical (7):** job, marital, education, contact, month, day_of_week, poutcome

### Class Imbalance:
- **No:** 64.7%
- **Yes:** 35.3%

This imbalance meant I had to be careful with metrics like recall and precision, not just accuracy.

---

## Data Preprocessing

All preprocessing is handled by the `DataProcessor` class, which allows flexible experimentation with different configurations.

### Key Steps:

1. **Removing Unrealistic Values**
   - Age: must be between 18–100
   - Pdays: 0–999 (999 means "never contacted before")
   - Previous: 0–100 (number of prior contacts)
   - Only **51 rows (0.39%)** were removed

2. **Handling Missing Values**
   - The `euribor3m` column had **49.8% missing values**, so I dropped it entirely
   - Removed **40 additional rows** with missing data in other columns

3. **Outlier Detection**
   - Used the **IQR method** (1.5 × IQR rule)
   - Found **3,873 outliers (29.59%)** - too many to remove without losing significant information
   - Tested three strategies: remove, clip to IQR bounds, or keep them
   - **Final choice:** kept outliers, as models like tree-based ensembles handle them well

4. **Special Value Encoding**
   - The `pdays` column uses **999** to indicate "never contacted before" - I experimented with replacing it with -1, 0, or the median, but it didn't significantly impact results (91% of rows have this value anyway)

5. **Dropping the `duration` Column**
   - This feature has high correlation with the target (0.48) but isn't available *before* calling the client - using it would cause **data leakage**

6. **Encoding Categorical Variables**
   - Binary features: yes=1, no=0, unknown=-1
   - Nominal features: **one-hot encoding**

7. **Scaling**
   - Tested **MinMaxScaler** and **StandardScaler** from sklearn
   - **StandardScaler** worked better for neural networks

---

## Exploratory Data Analysis (EDA)

I spent a lot of time visualizing relationships in the data. Here are some highlights:

### Target Variable Distribution
![Target Distribution](docs/assets/target_var_pie.png)

### Key Insights:

- **Retirees and students** had the highest subscription rates (80%+)
- **Cellular contact** outperformed landline
- **First contact** had the best conversion rate (~28%) - repeated contacts annoyed people
- **Lower Euribor3m** (interbank interest rate) correlated with higher subscription rates (-0.43 correlation)
- Clients who subscribed in **previous campaigns** were much easier to convert again

### Example: Subscription Rate by Job
![Subscription by Job](docs/assets/subscription_rate_job.png)

For more visualizations, check out eda.ipynb.

---

## Models & Experiments

### Traditional ML Models (sklearn)

I tested six baseline models with default preprocessing:

| Model | Test Accuracy |
|-------|--------------|
| **Gradient Boosting** | **80.61%** |
| Logistic Regression | 80.15% |
| Random Forest | 79.54% |
| Neural Network (MLP) | 79.46% |
| Decision Tree | 76.48% |
| K-Nearest Neighbors | 73.97% |

**Gradient Boosting** and **Logistic Regression** performed best, but both had **~48% recall** for the "yes" class - meaning they missed half of potential subscribers.

### Neural Networks (PyTorch)

I implemented several architectures in nn_model.ipynb:

#### 1. **Overfitting Example**
- 3 hidden layers, 256 neurons each, ReLU activation
- Trained for **2,000 epochs** with no regularization
- **Result:** 99.43% train accuracy, but only **70.57% test accuracy** - classic overfitting

![Overfitting Curves](docs/assets/overfit_training_curves.png)

#### 2. **Early Stopping**
- Same architecture, but stopped training after **20 epochs without validation improvement**
- **Result:** 79.21% train, **80.61% test** - much better generalization

![Early Stopping](docs/assets/early_stop_curves.png)

#### 3. **Dropout Regularization**
- Implemented custom dropout layer (probability = 0.5)
- Applied after each ReLU activation
- **Result:** Reduced overfitting significantly compared to the baseline

![Dropout Comparison](docs/assets/dropout_rates_comparision_acc.png)

---

## Hyperparameter Search

I ran a **grid search** over 144+ configurations testing:
- Architectures: 1–6 hidden layers
- Hidden dimensions: 32, 64, 128, 256, 512
- Learning rates: 1e-4 to 1e-2
- Early stopping patience: 20, 50, 100, 200 epochs
- Dropout: 0.3, 0.5

### Best Configuration:
- **Architecture:** 2 hidden layers (64 neurons each)
- **Learning rate:** 3e-4
- **Early stopping patience:** 50
- **Test accuracy:** **81.23%**

![Best Model](docs/assets/best_twolayer.png)

Interestingly, **simpler models performed better** - deep networks (6+ layers) tended to overfit even with dropout.

---

## Results & Takeaways

### Final Model Performance:
- **Train Accuracy:** 79.43%
- **Validation Accuracy:** 76.93%
- **Test Accuracy:** **81.23%**

### Confusion Matrix (Test Set):
![Best Confusion Matrix](docs/assets/best_twolayer_cm.png)

### Recommendations for the Bank:

- Target **retirees and students** (highest conversion rates)
- Use **mobile phones** over landlines
- **Limit calls to 2–3 per client** - more calls = lower success
- Time campaigns when **Euribor3m is low** (better economic conditions)
- **Prioritize previous customers** who responded positively before

---

## Files

- src/data_processor.py - Custom preprocessing class
- src/data_processing.ipynb - Experiments with sklearn models
- src/eda.ipynb - Exploratory data analysis and visualizations
- src/nn_model.ipynb - PyTorch neural network experiments
- docs/report.md - Full technical report (Slovak)
- docs/report.pdf - Full technical report (Slovak) in PDF format (written in LaTeX)

---

## Requirements

```python
numpy
pandas
matplotlib
seaborn
scikit-learn
torch
```

Install with:
```bash
uv sync
# or
pip install -r requirements.txt
```

---

## Acknowledgements

Dataset from the [UCI Machine Learning Repository](httpsassets/://archive.ics.uci.edu/ml/datasets/Bank+Marketing).

This project was completed as part of my coursework at **Slovak University of Technology in Bratislava**.

---

**Note:** This README is a summary - for full methodology, math notation, and Slovak-language explanations, see report.md.
