
# 🚗 Car Price Prediction

A Machine Learning project focused on predicting the selling prices of used cars using Python and regression algorithms.

The project explores a used-car dataset, applies data preprocessing and feature engineering techniques, and compares multiple regression models to identify the best-performing approach.

## 🎯 Problem

Predicting the selling price of a used car is challenging because its market value depends on several factors, such as:

- Manufacturing year and vehicle age
- Current market price
- Distance driven
- Fuel type
- Seller type
- Transmission type
- Number of previous owners

The goal of this project is to develop regression models that estimate used-car selling prices based on these characteristics.

## 📊 Dataset

The project uses a dataset named `cardata.csv`, containing information about used cars.

### Dataset Overview

| Property | Value |
|---|---|
| Dataset file | `cardata.csv` |
| Initial records | 301 |
| Initial features | 9 |
| Records after preprocessing | 275 |
| Problem type | Supervised Learning |
| Task | Regression |
| Target variable | `Selling_Price` |

### Dataset Features

| Feature | Description |
|---|---|
| `Car_Name` | Name of the car model |
| `Year` | Manufacturing year |
| `Selling_Price` | Selling price of the car (target) |
| `Present_Price` | Current ex-showroom price |
| `Kms_Driven` | Total kilometers driven |
| `Fuel_Type` | Fuel type (Petrol, Diesel, CNG) |
| `Seller_Type` | Seller category (Dealer or Individual) |
| `Transmission` | Transmission type (Manual or Automatic) |
| `Owner` | Number of previous owners |

The target variable is `Selling_Price`.

The original `Car_Name` and `Year` columns are removed after creating the `Age` feature.

## 🛠️ Project Workflow

The project follows an end-to-end Machine Learning workflow.

### 1. Data Loading and Exploration

- Load the dataset using Pandas.
- Inspect the dataset structure and dimensions.
- Explore statistical summaries.
- Check data types and missing values.
- Identify duplicate records.

### 2. Data Cleaning

The preprocessing stage includes:

- Checking for missing values.
- Identifying duplicate records.
- Removing duplicate entries.
- Detecting outliers using the Interquartile Range (IQR) method.
- Filtering outliers from selected numerical features.

After preprocessing, the dataset contains 275 records.

### 3. Feature Engineering

A new feature called `Age` is created:

`Age = 2026 - Year`

This feature represents the age of each vehicle based on the reference year used in the notebook.

The original `Year` and `Car_Name` columns are then removed.

### 4. Exploratory Data Analysis (EDA)

Exploratory analysis is performed to understand the dataset and identify relationships between features.

Visualizations include:

- Distribution plots for categorical variables.
- Correlation heatmap.
- Boxplots for numerical features.
- Scatter plots showing relationships between vehicle characteristics and selling prices.

### 5. Categorical Encoding

Categorical features are converted into numerical representations using One-Hot Encoding with `pandas.get_dummies()`.

The following columns are encoded:

- `Fuel_Type`
- `Seller_Type`
- `Transmission`
- `Owner`

The `drop_first=True` option is used to avoid redundant dummy variables.

### 6. Feature Scaling

Two scaling techniques are explored within the regression pipelines:

- `MinMaxScaler`
- `StandardScaler`

These transformations help prepare numerical features for regression algorithms.

### 7. Train-Test Split

The dataset is divided into training and testing sets:

| Parameter | Value |
|---|---|
| Training set | 80% |
| Testing set | 20% |
| Training records | 220 |
| Testing records | 55 |
| Random State | 42 |

### 8. Model Training and Optimization

Three regression approaches are implemented:

- Linear Regression
- Ridge Regression
- Polynomial Regression with Ridge regularization

GridSearchCV is used to optimize model hyperparameters.

### 9. Model Evaluation

The models are evaluated using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- Cross-Validation R²

Both test-set performance and cross-validation results are considered during model comparison.

## 🤖 Models

Three regression approaches are implemented and compared.

### 1. Linear Regression

Linear Regression is used as a baseline model to estimate the relationship between input features and selling prices.

**Configuration:**

- `LinearRegression`
- `MinMaxScaler`
- 10-Fold Cross-Validation

### 2. Ridge Regression

Ridge Regression extends Linear Regression by adding L2 regularization.

This helps control model complexity and reduce the risk of overfitting.

Hyperparameter optimization is performed using `GridSearchCV`.

**Tuned parameters:**

- Regularization strength (`alpha`)
- Solver

The selected configuration uses:

| Parameter | Value |
|---|---|
| Alpha | 0.95 |
| Solver | lsqr |

The optimized model is evaluated using 10-Fold Cross-Validation.

### 3. Polynomial Regression

Polynomial Regression is used to capture nonlinear relationships between vehicle features and selling prices.

`PolynomialFeatures` generates polynomial combinations of the input features.

Ridge Regression is used as the final estimator.

The following polynomial degrees are evaluated:

- Degree 1
- Degree 2
- Degree 3

GridSearchCV selects the best configuration.

**Best configuration:**

| Parameter | Value |
|---|---|
| Polynomial Degree | 2 |
| Ridge Alpha | 1 |
| Cross-Validation | 5-Fold |

Polynomial Regression with Degree 2 achieves the best test-set performance among the evaluated models.

## 🏆 Results

The models are evaluated on the held-out test set.

### Test Set Performance

| Model | MSE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 1.3903 | 1.1791 | 0.8828 |
| Ridge Regression | 1.3960 | 1.1815 | 0.8823 |
| Polynomial Regression (Degree 2) | 0.4567 | 0.6758 | 0.9615 |

### Best Model

<badge color="success">Best Test Performance</badge>

**Polynomial Regression (Degree 2)** achieved the best results:

- MSE: 0.4567
- RMSE: 0.6758
- R² Score: 0.9615

The model achieved an R² score of approximately 0.96 on the test set, indicating that it explains a large proportion of the variation in the target values under the current evaluation setup.

### Cross-Validation

The notebook also evaluates model performance using 10-Fold Cross-Validation.

The tuned Polynomial Ridge model achieved:

- 5-Fold GridSearchCV R²: 0.9372
- 10-Fold Cross-Validation R²: 0.9399

These results provide an additional assessment of the model beyond the single train-test split.

**Note:** Results are based on the current notebook implementation. They should be interpreted in the context of the dataset size and preprocessing choices.

## 💡 Key Takeaways

Through this project, I practiced:

- Loading and exploring real-world datasets using Pandas.
- Performing Exploratory Data Analysis (EDA).
- Identifying and handling duplicate records.
- Detecting and filtering outliers using the IQR method.
- Creating new features through Feature Engineering.
- Encoding categorical variables using One-Hot Encoding.
- Understanding and applying feature scaling.
- Implementing Linear Regression and Ridge Regression.
- Using Polynomial Features to capture nonlinear relationships.
- Applying regularization to regression models.
- Performing hyperparameter tuning with GridSearchCV.
- Evaluating models using MSE, RMSE, and R².
- Applying cross-validation to assess model performance.
- Comparing multiple regression approaches.

## ⚠️ Limitations

The current implementation has several limitations:

- **Small Dataset:** The dataset contains only 301 original records, which limits the amount of information available for training and evaluation.
- **Reference Year:** The `Age` feature uses a fixed reference year of 2026. This value should be updated dynamically or explicitly configured when the model is reused.
- **Outlier Filtering:** Removing outliers may also remove valid but unusual vehicles, potentially reducing the model's ability to generalize to extreme cases.
- **Preprocessing Pipeline:** Categorical encoding is performed before the train-test split. A more robust implementation would fit preprocessing transformations using training data only.
- **Limited Model Comparison:** Only three regression approaches are evaluated.
- **Limited Dataset Coverage:** The model may not generalize well to different markets, vehicle categories, or future market conditions.
- **No External Validation:** The model is not evaluated on an independent dataset from another source.

The reported metrics should not be interpreted as a guarantee of real-world prediction accuracy.

## 🛠️ Technologies Used

- Python 3
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Git
- GitHub

## ⚙️ Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/aghamohammadrafipardis-tech/car-price-prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd car-price-prediction
```

### 3. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Open the Notebook

Open the following notebook:

`CarPrice (3).ipynb`

Make sure the dataset file `cardata.csv` is located in the same directory as the notebook.

Run the notebook cells sequentially to reproduce the analysis and model evaluation.

## 📖 What I Learned

This project helped me strengthen my understanding of the Machine Learning workflow, especially regression problems.

Key learning outcomes include:

- Understanding the relationship between vehicle characteristics and selling prices.
- Preparing real-world tabular datasets for Machine Learning.
- Applying data cleaning and feature engineering techniques.
- Understanding the effect of categorical encoding and feature scaling.
- Learning how regularization can improve regression models.
- Exploring nonlinear relationships through polynomial features.
- Optimizing model parameters with GridSearchCV.
- Using cross-validation for more reliable model assessment.
- Comparing model performance using regression metrics.
- Recognizing the importance of leakage-safe preprocessing.

## 🚀 Future Improvements

Potential improvements for future versions include:

- Building a complete preprocessing pipeline using `ColumnTransformer` and `Pipeline`.
- Moving categorical encoding inside the pipeline to prevent preprocessing leakage.
- Replacing the fixed reference year with a configurable or dynamic value.
- Comparing additional regression algorithms, such as:
  - Decision Tree Regressor
  - Random Forest Regressor
  - Gradient Boosting Regressor
  - XGBoost
- Exploring more advanced feature engineering techniques.
- Applying more extensive hyperparameter optimization.
- Evaluating model stability using repeated cross-validation.
- Analyzing feature importance and model interpretability.
- Testing the model on additional used-car datasets.
- Developing an interactive web application for car price prediction.

## 📁 Project Structure

```text
car-price-prediction/
│
├── .gitignore
│
├── cardata.csv
│   # Used-car dataset
│
├── CarPrice (3).ipynb
│   # Data exploration, preprocessing,
│   # feature engineering, model training,
│   # hyperparameter tuning and evaluation
│
└── README.md
    # Project documentation
```

## ▶️ How to Run

1. Clone the repository.
2. Install the required Python libraries.
3. Ensure `cardata.csv` is in the project directory.
4. Launch Jupyter Notebook.
5. Open `CarPrice (3).ipynb`.
6. Execute the notebook cells sequentially.
7. Review the visualizations, model comparisons, and evaluation metrics.

## 👩‍💻 Author

**Pardis Aghamohammadrafi**
