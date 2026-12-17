
# Forest Cover Type Classification

Multi-class classification of forest cover types from cartographic features, using the **Covertype** dataset and a full scikit-learn pipeline with a tuned **LightGBM** model.

**Final result on the held-out test set: Accuracy 0.882 | Macro F1 0.814**

---

## Problem

Given cartographic and environmental measurements of a 30m x 30m patch of forest (elevation, slope, distance to water/roads/fire points, soil type, ...), predict which of **7 forest cover types** grows there.

## Dataset

- **Source:** `sklearn.datasets.fetch_covtype` (UCI Covertype, Roosevelt National Forest, Colorado)
- **Size:** 581,012 samples, 54 features
- **Split:** 80% train / 20% test, stratified, `random_state=42`
- **Features:**
  - 10 numeric: `Elevation`, `Aspect`, `Slope`, `Horizontal/Vertical_Distance_To_Hydrology`, `Horizontal_Distance_To_Roadways`, `Hillshade_9am/Noon/3pm`, `Horizontal_Distance_To_Fire_Points`
  - 4 binary columns: `Wilderness_Area` (one-hot)
  - 40 binary columns: `Soil_Type` (one-hot)
- **Target:** `Cover_Type` (classes 1 to 7)

The target is **imbalanced**: class 2 is about 48.8% of the data and class 1 about 36.5%, while class 4 is only about 0.5%. Because of this, **Macro F1** was used as the main metric (alongside ROC-AUC OvR and accuracy), not accuracy alone.

## Approach

### 1. EDA
- No missing values; checked that the soil columns are already valid one-hot encodings (exactly one soil type per row).
- Correlation heatmap and histograms for the numeric features.
- Skewness analysis to decide which columns need transformation.

### 2. Preprocessing and feature engineering
| Step | Columns | Why |
|---|---|---|
| `log1p` + StandardScaler | `Horizontal_Distance_To_Roadways`, `Horizontal_Distance_To_Fire_Points` | right-skewed |
| Reflected log (custom transformer) + StandardScaler | `Hillshade_9am`, `Hillshade_Noon` | left-skewed |
| StandardScaler | `Elevation`, `Slope`, `Hillshade_3pm`, hydrology distances, `Aspect` | scale only |
| `Hydro_Distance` | from horizontal and vertical distance to hydrology | Euclidean distance to nearest water |
| `Aspect_sin`, `Aspect_cos` | from `Aspect` | aspect is circular (0 and 360 degrees are the same direction) |

Two custom scikit-learn transformers were written for this: `LogTransformer` and `ReflectedLogTransformer`. Everything is wrapped in a `ColumnTransformer` + `Pipeline`, so the exact same preprocessing runs at train and test time with no leakage.

### 3. Model selection
4 models were compared with 3-fold stratified cross-validation on a **50,000-row stratified sample** (for speed):

| Model | ROC-AUC (OvR) | Macro F1 | Accuracy |
|---|---|---|---|
| **LightGBM** | **0.9755** | **0.7598** | **0.8329** |
| XGBoost | 0.9698 | 0.7373 | 0.8051 |
| Random Forest | 0.9728 | 0.7071 | 0.8242 |
| Logistic Regression (softmax) | 0.8689 | 0.3354 | 0.6797 |

Linear softmax regression is clearly not enough for this problem, and the tree ensembles win. LightGBM was chosen for the best Macro F1.

### 4. Hyperparameter tuning
`RandomizedSearchCV` (10 iterations, 3-fold CV, scoring = Macro F1) over `n_estimators`, `num_leaves`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_samples`.

- **Best CV Macro F1:** 0.788
- **Best parameters:** `n_estimators=452`, `num_leaves=108`, `learning_rate=0.133`, `min_child_samples=31`, `subsample=0.716`, `colsample_bytree=0.997`

## Results (test set, 116,203 samples)

| Metric | Score |
|---|---|
| Accuracy | **0.8821** |
| Macro F1 | **0.8143** |

Per-class report (labels 0 to 6 correspond to cover types 1 to 7):

| Cover type | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 | 0.89 | 0.87 | 0.88 | 42,368 |
| 2 | 0.88 | 0.92 | 0.90 | 56,661 |
| 3 | 0.86 | 0.87 | 0.87 | 7,151 |
| 4 | 0.80 | 0.68 | 0.74 | 549 |
| 5 | 0.88 | 0.54 | 0.67 | 1,899 |
| 6 | 0.82 | 0.72 | 0.76 | 3,473 |
| 7 | 0.94 | 0.83 | 0.88 | 4,102 |

The model is strong on the major classes. The weaker spots are the rare classes, especially type 5 (recall 0.54) and type 4 (recall 0.68), which is expected given the imbalance.

> **Note:** the tuned model evaluated above was fitted on the 50k stratified sample used during the search. Training on the full training set should improve the scores further.

## Possible improvements
- Train the final model on the **full** training set (about 465k rows) and evaluate it on the test set.
- Handle imbalance with `class_weight='balanced'` or resampling to lift recall on classes 4 and 5.
- Run more tuning iterations (`n_iter`) or use Optuna.
- Compare the engineered features against the original ones (feature importance / ablation).

## Tech stack
Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, Matplotlib, Seaborn, Google Colab

## How to run
```bash
git clone https://github.com/mohraelmaher/<your-repo-name>.git
cd <your-repo-name>
pip install pandas numpy scikit-learn lightgbm xgboost matplotlib seaborn
jupyter notebook covtype.ipynb
```
The dataset is downloaded automatically by `fetch_covtype()`, so no data file is included in this repo.

## Project structure
```
.
├── covtype.ipynb   # full workflow: EDA -> features -> model selection -> tuning -> evaluation
└── README.md
```

## Author
**Mohrael Maher Aiad**
[GitHub](https://github.com/mohraelmaher) | [LinkedIn](https://linkedin.com/in/mohrael-maher-6893a1347)
