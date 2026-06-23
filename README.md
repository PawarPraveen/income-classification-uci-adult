# XGBoost Adult Income Prediction

This repository contains a Jupyter notebook, `Xgboost_Algo.ipynb`, that builds and evaluates machine learning models to predict whether a person earns more than $50K per year using the UCI Adult dataset.

## Dataset

The dataset is the UCI Adult Census Income dataset:
- https://archive.ics.uci.edu/dataset/2/adult

The notebook expects these files:
- `adult.data`
- `adult.test`

> Note: The notebook currently loads the files from `/content/adult.data` and `/content/adult.test`, which is a common path in Google Colab. Update the file paths if you run the notebook locally.

## Notebook Workflow

The notebook performs the following steps:

1. **Load data**
   - Reads `adult.data` and `adult.test` into pandas DataFrames
   - Uses a predefined list of column names
   - Handles missing values marked as `?`

2. **Exploratory Data Analysis (EDA)**
   - Visualizes numerical feature distributions with histograms
   - Plots categorical feature counts
   - Shows income class balance as a pie chart
   - Plots relationships between categorical features and income
   - Uses boxplots, KDE, scatterplots, violin plots, and pairplots to explore feature relationships

3. **Data preprocessing**
   - Cleans the target variable in the test set by removing trailing periods
   - Converts the target `income` column to binary labels: `>50K` -> 1 and `<=50K` -> 0
   - Splits data into features (`X`) and target (`y`)
   - Identifies categorical and numerical features
   - Builds a preprocessing pipeline using `ColumnTransformer`:
     - `StandardScaler` for numerical features
     - `OneHotEncoder` for categorical features
   - Transforms training and test data with the pipeline

4. **Model training and evaluation**
   - Trains and evaluates four classification models using default parameters:
     - Logistic Regression
     - Decision Tree Classifier
     - Random Forest Classifier
     - XGBoost Classifier
   - Prints classification reports and accuracy for each model

5. **XGBoost hyperparameter tuning**
   - Uses `GridSearchCV` with a parameter grid for XGBoost:
     - `n_estimators`: [100, 200]
     - `learning_rate`: [0.05, 0.1]
     - `max_depth`: [3, 5]
     - `subsample`: [0.7, 0.9]
     - `colsample_bytree`: [0.7, 0.9]
   - Runs 3-fold cross-validation and selects the best XGBoost model
   - Evaluates the optimized model on the test set

## Dependencies

Recommended Python packages:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- xgboost

You can install the required packages with:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost
```

## How to run

1. Download the dataset files from the UCI repository.
2. Place `adult.data` and `adult.test` in the notebook environment.
3. Open `Xgboost_Algo.ipynb` in Jupyter Notebook or JupyterLab.
4. Update the file paths in the first code cell if needed.
5. Execute the notebook cells in order.

## Notes

- The notebook uses `eval_metric='logloss'` and `use_label_encoder=False` for the XGBoost classifier to suppress warnings.
- The `adult.test` file contains a header row, which is skipped during loading.
- This notebook is experimental and designed for learning and demonstration rather than production deployment.
