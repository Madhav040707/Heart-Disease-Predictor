# Cardiovascular Disease Prediction

## Project Overview
This project uses a machine-learning classification model to predict whether a record indicates cardiovascular disease (`cardio` = 1) or its absence (`cardio` = 0). The work is implemented in the `Model.ipynb` Jupyter Notebook and uses a Random Forest classifier.

## Dataset
The notebook loads a CSV file named `data.csv`.

- Initial dataset size: **68,205 rows × 17 columns**
- Target column: `cardio`
- The notebook's final cleaned dataset: **64,939 rows × 13 columns**
- The dataset contains health and lifestyle information, including age, gender, height, weight, blood pressure, cholesterol, glucose, smoking, alcohol consumption, physical activity, BMI, and the cardiovascular-disease target.

### Main features
| Feature | Description |
|---|---|
| `gender` | Gender category encoded as 1 or 2 |
| `height` | Height in centimeters |
| `weight` | Weight in kilograms |
| `ap_hi` | Systolic blood pressure |
| `ap_lo` | Diastolic blood pressure |
| `cholesterol` | Cholesterol category |
| `gluc` | Glucose category |
| `smoke` | Smoking indicator |
| `alco` | Alcohol-consumption indicator |
| `active` | Physical-activity indicator |
| `age_years` | Age in years |
| `bmi` | Body Mass Index, recalculated in the notebook |
| `cardio` | Target: 1 = disease present, 0 = disease absent |

## Workflow

### 1. Data loading and inspection
- Read `data.csv` using Pandas.
- Inspect the dataset with `head()`, `info()`, and `describe()`.
- Check for missing values.

### 2. Data cleaning
- Check and remove exact duplicate rows.
- Check duplicate IDs and stop if duplicate IDs are found.
- Identify identical feature rows with different IDs.
- Remove the columns `id`, `age`, `bp_category`, and `bp_category_encoded` from the modeling dataset.
- Validate plausible ranges for age, height, weight, and blood-pressure measurements.
- Check that systolic blood pressure (`ap_hi`) is greater than diastolic blood pressure (`ap_lo`).
- Recalculate BMI using:

  ```python
  bmi = weight / (height / 100) ** 2
  ```

- Remove invalid BMI values (missing, non-finite, or non-positive).
- Use the Interquartile Range (IQR) method to flag outliers in age, height, weight, systolic BP, diastolic BP, and BMI. The notebook notes that flagged IQR outliers are reviewed and plausible medical extremes are retained.
- Perform a final duplicate and missing-value check.

### 3. Exploratory Data Analysis (EDA)
The notebook includes:
- A correlation heatmap for numeric variables.
- Count plots for categorical and binary variables.
- Count plots showing categorical feature distributions by cardiovascular-disease target.
- Histograms with KDE curves for age, height, weight, blood pressure, and BMI.
- A plot of the target-class distribution.

### 4. Model preparation
- Features (`X`): all cleaned columns except `cardio`.
- Target (`y`): `cardio`.
- Split into training and testing data using an **80/20 split**.
- Use `random_state=42` and stratification to preserve target-class proportions.

### 5. Model training
A Random Forest classifier is trained with the initial configuration:

```python
RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
```

### 6. Evaluation
The notebook evaluates predictions using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

### 7. Hyperparameter tuning
`RandomizedSearchCV` is used to tune the Random Forest.

- Number of parameter combinations sampled: 20
- Cross-validation: 3 folds
- Scoring metric: recall
- Random state: 42

The tuned model is evaluated on the same test set and compared with the original model.

### 8. Feature importance
The notebook calculates and visualizes Random Forest feature importances.

## Results

### Original vs. tuned Random Forest

| Metric | Original Model | Tuned Model |
|---|---:|---:|
| Accuracy | 69.16% | 70.16% |
| Precision | 69.62% | 70.79% |
| Recall | 69.26% | 69.84% |
| F1-score | 69.44% | 70.31% |

The tuned model improves all four reported metrics in the notebook.

### Tuned model's top features
The notebook reports the following feature-importance ranking:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `ap_hi` | 0.1932 |
| 2 | `bmi` | 0.1809 |
| 3 | `age_years` | 0.1437 |
| 4 | `weight` | 0.1308 |
| 5 | `height` | 0.1239 |
| 6 | `ap_lo` | 0.1117 |

These are model feature-importance values, not causal effects.

## Interactive prediction
At the end of the notebook, the user can enter a person's health and lifestyle values. The notebook calculates BMI and uses the tuned model to output a predicted class.

The prediction labels are:
- `1`: Cardiovascular Disease Present
- `0`: Cardiovascular Disease Absent

## Requirements
The notebook uses these Python libraries:

- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn

## How to run
1. Clone or download the project files.
2. Place `data.csv` in the same directory as `Model.ipynb` (or adjust the CSV path in the notebook).
3. Install the dependencies:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

4. Start Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open `Model.ipynb` and run the cells in order.

## Limitations and Disclaimer
- The notebook's prediction is a machine-learning output based on the dataset and features used; it is **not a medical diagnosis**.
- The model's reported performance is around 70% on the notebook's held-out test set. It should not be used for real clinical decisions without proper validation, clinical review, and additional testing.
- The notebook does not document the dataset's source or a formal clinical validation process.

## Files
- `Model.ipynb` — data cleaning, EDA, model training, evaluation, hyperparameter tuning, feature importance, and interactive prediction.
- `data.csv` — input dataset required to run the notebook (not included in the uploaded notebook itself).
- `README.md` — project documentation.
