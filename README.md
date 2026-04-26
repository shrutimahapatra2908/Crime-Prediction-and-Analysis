 Crime Prediction & Clustering — Toronto MCI Dataset

A machine learning project that analyzes and predicts major crime incidents (MCI) in Toronto using clustering (K-Means + PCA) and classification (Random Forest, Gradient Boosting) techniques on open crime data from 2014 to 2019.

---

 Overview

This notebook explores patterns in Toronto's Major Crime Indicators dataset, clusters neighborhoods by crime type, and builds classification models to predict the category of a reported crime based on contextual features such as time, location, and premise type.

---

 Dataset

- **Source:** Toronto Police Service — Major Crime Indicators (MCI)
- **File:** `MCI_2014_to_2019.csv`
- **Time Range:** 2014 – 2019
- **Key Columns Used:**
  - `occurrenceyear`, `occurrencemonth`, `occurrenceday`, `occurrencehour`, `occurrencedayofweek`
  - `MCI` — crime type (Assault, Auto Theft, Break & Enter, Robbery, Theft Over)
  - `premisetype` — location category (House, Apartment, Outside, etc.)
  - `Hood_ID`, `Division`, `Neighbourhood`
  - `Lat`, `Long` — geographic coordinates

---

 Tech Stack

| Category | Libraries |
|---|---|
| Data Processing | `pandas`, `numpy` |
| Machine Learning | `scikit-learn` (KMeans, RandomForest, GradientBoosting, PCA) |
| Visualization | `matplotlib`, `seaborn` |
| Preprocessing | `StandardScaler`, `OneHotEncoder` |
| Evaluation | `silhouette_score`, `confusion_matrix`, `classification_report` |

---

 Methodology

 1. Data Preprocessing
- Removed duplicate records using `event_unique_id`
- Dropped irrelevant columns (report date fields, raw coordinate columns, etc.)
- Applied `pd.factorize()` to encode categorical variables (MCI type, month, premise, division, neighborhood)

 2. Exploratory Data Analysis
- **Bar charts** — assault subtypes, crime indicators by category
- **Heatmap** — monthly distribution of each crime type
- **Line chart** — crime frequency by hour of the day
- **Scatter plot** — geographic distribution of crimes across Toronto (Lat/Long)

 3. Clustering (Unsupervised)
- Grouped crimes by **neighbourhood** and **MCI type** (year-wise: 2015, 2016, 2017)
- Applied **StandardScaler** for feature normalization
- Used the **Elbow Method** to find the optimal number of clusters (k)
- Ran **K-Means Clustering** both with and without **PCA (3 components)**
- Compared cluster structures visually and measured runtime
- Identified **high-crime neighbourhoods** per cluster label

 4. Classification (Supervised)
- Target variable: `MCI` (crime type)
- Split: 75% train / 25% test
- Models trained:
  - **Random Forest Classifier** (100 estimators, entropy criterion)
  - **Random Forest with One-Hot Encoding**
  - **Gradient Boosting Classifier**
- Evaluated with: Accuracy Score, Confusion Matrix, Classification Report

---

 Results

| Model | Notes |
|---|---|
| Random Forest | Trained on factorized features |
| Random Forest + OHE | Trained using One-Hot Encoded features |
| K-Means (k=2) | Applied to 2015 neighbourhood crime data |
| K-Means + PCA | Reduced to 3 principal components for faster runtime |

> Cluster labels were used to identify **violent vs. non-violent crime neighbourhoods** in Toronto.

---

 Getting Started

 Prerequisites

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

 Run the Notebook

1. Clone this repository:
   ```bash
   git clone https://github.com/Crime-Prediction-and-Analysis/7th-Semester-Project.git
   cd 7th-Semester-Project
   ```

2. Download the dataset (`MCI_2014_to_2019.csv`) from the [Toronto Police Open Data Portal](https://data.torontopolice.on.ca/) and place it in the working directory.

3. Open the notebook:
   ```bash
   jupyter notebook "Crime Prediction_clustering.ipynb"
   ```

4. Update the dataset path in the second cell:
   ```python
   df = pd.read_csv("/your/path/to/MCI_2014_to_2019.csv")
   ```

---

 Project Structure

```
├── Crime Prediction_clustering.ipynb   # Main analysis notebook
├── MCI_2014_to_2019.csv                # Dataset (not included, download separately)
└── README.md
```

---

 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is for academic/educational purposes. Dataset is sourced from Toronto Police Service Open Data and is subject to their respective terms of use.
