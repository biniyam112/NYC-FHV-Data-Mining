# New York City For Hire Vehicle Data Analysis

A reproducible workflow in three Jupyter Notebooks that evaluates NYC ride-sharing behavior through preprocessing, unsupervised clustering, and supervised classification. The analysis supports operational decisions by (1) identifying natural trip groupings and (2) predicting whether a passenger who opted in will actually share a trip using pre-dispatch features.

## Project files

- **task_1_eda.ipynb** — data import, imputation, exploratory data analysis, IQR outlier removal, correlation filtering, feature engineering (fare-per-mile, fare-per-time, avg speed), and normalization. Produces the cleaned dataset for downstream notebooks.
- **task_2_unsupervised_learning.ipynb** — hierarchical clustering (multiple linkages), K-Means (elbow, silhouette, DBI, CH), DBSCAN, PCA, and cluster validation. Primary finding: a stable two-cluster structure.
- **task_3_supervised_learning.ipynb** — target definition and leakage removal, derived temporal features, model training and tuning for KNN, GaussianNB, and Random Forest, and evaluation (accuracy, precision, recall, F1, confusion matrix, ROC-AUC). Random Forest yields the strongest performance.

## Required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

Key imports used across notebooks:

```python
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_auc_score, RocCurveDisplay)
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
```

## Execution

1. Clone repository and open a terminal in the project directory.
2. Launch Jupyter: `jupyter notebook`.
3. Run notebooks in order:
   1. `tark_1_eda.ipynb` (produce or save cleaned dataset)
   2. `task_2_unsupervised_learning.ipynb` (load cleaned dataset)
   3. `task_3_supervised_learning.ipynb` (load cleaned dataset)

**Note:** Re-run Notebook 1 whenever preprocessing or engineered features are modified. Notebooks 2 and 3 assume the dataset output from Notebook 1.

## Brief results

- **Dimensionality reduction & feature engineering:** correlated trip time, trip miles, and base fare were reduced; derived features preserved relationships while improving clustering behavior. Outliers removed with IQR.
- **Unsupervised:** K-Means and hierarchical clustering consistently indicate two principal clusters. DBSCAN performed poorly due to uniform density after outlier removal. PCA confirmed separability in a low-dimensional projection.
- **Supervised:** Random Forest outperforms KNN and GaussianNB on accuracy, recall, F1, and ROC-AUC; KNN is competitive but slower at inference; GaussianNB underperforms due to violated independence assumptions.

Report the corresponding scalar metrics: accuracy, precision, recall, F1, and AUC alongside the figures.

## Reproducibility and notes

- Ensure consistent random seeds for clustering and model training where comparability is required.
- Remove features that introduce post-dispatch leakage (e.g., dropoff time, tips, driver pay).
- The pipeline and conclusions are reproducible with the provided notebooks and dependencies.
