# Ola Driver Churn Prediction — Ensemble Learning

## About
Ola is a major ride-hailing platform facing high driver attrition rates. This project predicts whether a driver will leave the company using historical and demographic data, enabling proactive retention strategies.

## Problem Statement
High driver churn creates:
- **Operational challenges** — constant need to recruit new drivers
- **Retention issues** — drivers leave due to dissatisfaction, better offers, or other factors
- **Financial impact** — acquiring new drivers is more expensive than retaining existing ones

## Dataset
- **Source:** `ola_driver.csv`
- **Size:** 19,104 rows × 14 columns (monthly records per driver)
- **Unique Drivers:** 2,381

### Features
| Feature | Description |
|---|---|
| MMM-YY | Monthly reporting date |
| Driver_ID | Unique driver identifier |
| Age | Driver's age |
| Gender | Male (0) / Female (1) |
| City | City code (29 unique cities) |
| Education_Level | 0 = 10+, 1 = 12+, 2 = Graduate |
| Income | Monthly average income |
| Dateofjoining | Date driver joined |
| LastWorkingDate | Date driver left (NaN if still active) |
| Joining Designation | Initial designation (1–5) |
| Grade | Grade during reporting period (1–5) |
| Total Business Value | Monthly business value (can be negative) |
| Quarterly Rating | Performance rating (1–4) |

### Target Variable
- **churn**: 1 = driver left (LastWorkingDate is populated), 0 = still active

## Approach

### 1. Data Processing
- Removed unnecessary columns (`Unnamed: 0`)
- Converted date columns to datetime format
- Encoded categorical variables (Gender, City, Education_Level, Grade, Joining Designation)
- Handled missing values (Age: 61 missing, Gender: 52 missing)

### 2. Feature Engineering
- **churn** — binary target derived from `LastWorkingDate`
- **Rating_increase** — whether quarterly rating improved over time (1 = yes, 0 = no)
- **Income_increase** — whether income increased over time (1 = yes, 0 = no)
- Aggregated monthly records per driver using groupby operations (first/last/sum/mean)

### 3. Key Observations
- ~85% of drivers had no rating improvement
- ~98% of drivers experienced no income increase
- Majority of drivers rated poorly (Quarterly Rating = 1)
- Significant class imbalance in the target variable

### 4. Techniques Used
- **KNN Imputation** — for handling missing values based on data point similarity
- **SMOTE** (Synthetic Minority Oversampling) — to address class imbalance
- **Ensemble Learning — Bagging** (Random Forest) — combines multiple models to reduce variance
- **Ensemble Learning — Boosting** — iterative error correction with weak learners
- **MinMaxScaler** — feature normalization
- **RandomizedSearchCV** — hyperparameter tuning

### 5. Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- ROC Curve & AUC Score
- Precision-Recall Curve

## Tech Stack
- Python 3
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- imbalanced-learn (SMOTE)

## Project Structure
```
├── OLA_Ensemble_Learning-k-MASTERCOPY.ipynb   # Main analysis notebook
├── OLA_Ensemble_Learning_Ashok Sanke.pdf      # Report
└── README.md
```

## How to Run
1. Clone the repository
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
   ```
3. Place `ola_driver.csv` in the project root
4. Open and run the Jupyter notebook:
   ```bash
   jupyter notebook "OLA_Ensemble_Learning-k-MASTERCOPY.ipynb"
   ```

## Author
Ashok Sanke
