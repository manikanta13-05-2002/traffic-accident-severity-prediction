# Traffic Accident Severity Prediction — Addis Ababa RTA

Exploratory analysis and machine learning on the **Addis Ababa Road Traffic Accident (RTA)** dataset, built to understand the conditions that drive accident severity and to predict it from situational features.

## 📌 Overview

This project walks through a complete data science pipeline on real-world road traffic accident data — from cleaning and exploratory analysis to clustering, classification, handling class imbalance, and pattern mining.

## 🔎 What's Inside

- **Exploratory Data Analysis (EDA):** accident counts broken down by light conditions, weather conditions, and other situational factors.
- **Unsupervised learning:** `KMeans` clustering to surface natural groupings of accident scenarios.
- **Supervised learning:** a `Decision Tree` classifier to predict accident severity, with one-hot encoding of categorical features via `ColumnTransformer`.
- **Class imbalance handling:** `SMOTE` (imbalanced-learn) to oversample minority severity classes for fairer model training.
- **Association rule mining:** `mlxtend` to discover frequent co-occurring conditions linked to higher-severity accidents.

## 🛠️ Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `imbalanced-learn (SMOTE)` · `mlxtend` · `Matplotlib` · `Seaborn` · `Jupyter Notebook`

## 🚀 Getting Started

```bash
pip install pandas numpy scikit-learn imbalanced-learn mlxtend matplotlib seaborn
jupyter notebook Traffic_Accident_Analysis_Addis_ababa.ipynb
```

## 📊 Key Takeaways

- Identified environmental conditions (e.g. light and weather) most associated with accident frequency and severity.
- Compared clustering and classification approaches on encoded categorical features.
- Used SMOTE and association rules to address imbalance and reveal interpretable risk patterns.

---
*Author: Mani Kanta Jonnalagadda*
