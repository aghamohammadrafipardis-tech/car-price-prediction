# 🚗 Car Price Prediction

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.x-blue?logo=python\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Machine%20Learning-Regression-orange?logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Machine%20Learning-Regression-orange?logo=scikitlearn\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Scikit--learn-Modeling-F7931E?logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Scikit--learn-Modeling-F7931E?logo=scikitlearn\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Status-Completed-success](https://img.shields.io/badge/Status-Completed-success)" />
\</p>

\<p align="center">
&#x20; \<b>An End-to-End Machine Learning Project for Predicting Used Car Prices\</b>
\</p>

\<p align="center">
&#x20; Exploring vehicle data, building regression models, and generating data-driven price predictions.
\</p>

---

## 📌 Table of Contents

- [🌟 Project Overview](#-project-overview)
- [🎯 Business Problem](#-business-problem)
- [💡 Project Objectives](#-project-objectives)
- [📊 Dataset Description](#-dataset-description)
- [⚙️ Project Workflow](#️-project-workflow)
- [🔍 Exploratory Data Analysis](#-exploratory-data-analysis)
- [🧹 Data Preprocessing](#-data-preprocessing)
- [🛠️ Feature Engineering](#️-feature-engineering)
- [🤖 Machine Learning Models](#-machine-learning-models)
- [📈 Model Evaluation](#-model-evaluation)
- [💻 Technologies & Libraries](#-technologies--libraries)
- [📂 Project Structure](#-project-structure)
- [🚀 Installation & Usage](#-installation--usage)
- [🧠 Skills Demonstrated](#-skills-demonstrated)
- [⚠️ Limitations](#️-limitations)
- [🔮 Future Improvements](#-future-improvements)
- [👩‍💻 Author](#-author)

---

## 🌟 Project Overview

**Car Price Prediction** is a supervised machine learning project designed to estimate the selling prices of used vehicles based on their specifications and historical data.

The project follows an end-to-end machine learning workflow, including data exploration, cleaning, preprocessing, feature engineering, model development, hyperparameter tuning, and performance evaluation.

Multiple regression algorithms are implemented and compared to investigate their predictive performance.

## 🎯 Business Problem

Estimating the market value of a used vehicle can be challenging because several factors influence its price.

These factors include:

- 🚘 Manufacturing year
- 💰 Present market price
- 🛣️ Distance driven
- ⛽ Fuel type
- ⚙️ Transmission type
- 🏪 Seller type
- 👤 Previous ownership

This project applies machine learning techniques to analyze these factors and develop a data-driven approach to used-car price estimation.

## 💡 Project Objectives

- Analyze and understand the dataset.
- Identify important features affecting vehicle prices.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Create meaningful features.
- Develop and compare regression models.
- Apply cross-validation techniques.
- Optimize model hyperparameters.
- Evaluate prediction performance.
- Analyze prediction errors and model behavior.

## 📊 Dataset Description

The project uses a used-car dataset containing **301 records and 9 original features**.

### Dataset Features

| Feature         | Description                  |
| --------------- | ---------------------------- |
| `Car_Name`      | Name or model of the vehicle |
| `Year`          | Manufacturing year           |
| `Selling_Price` | Actual selling price         |
| `Present_Price` | Current market price         |
| `Kms_Driven`    | Total kilometers driven      |
| `Fuel_Type`     | Fuel category                |
| `Seller_Type`   | Type of seller               |
| `Transmission`  | Transmission category        |
| `Owner`         | Number of previous owners    |

🎯 **Target Variable:** `Selling_Price`

The objective is to predict the selling price based on the available vehicle features.

## ⚙️ Project Workflow

The project follows these main stages:

1. 📥 Importing libraries and loading data
2. 🔎 Initial data inspection
3. 🧹 Data cleaning
4. 📊 Exploratory Data Analysis
5. 🛠️ Feature engineering
6. ✂️ Train-test splitting
7. 🔄 Data preprocessing pipelines
8. 🤖 Regression model training
9. 🎛️ Hyperparameter tuning
10. 📈 Model evaluation
11. 🔁 Cross-validation
12. 🚗 Prediction for new vehicle data

## 🔍 Exploratory Data Analysis

EDA is performed to understand the dataset, discover patterns, and investigate relationships between vehicle characteristics and selling prices.

### Analysis Includes

- Dataset dimensions and data types
- Descriptive statistical analysis
- Missing-value inspection
- Duplicate detection
- Numerical feature distributions
- Relationships between numerical variables
- Categorical feature comparisons
- Feature correlation analysis

### 📉 Data Visualizations

The notebook includes:

- 📊 Histograms
- 🔵 Scatter plots
- 📦 Box plots
- 🔥 Correlation heatmaps
- 🎯 Actual vs. Predicted plots
- 📉 Residual analysis plots

## 🧹 Data Preprocessing

The preprocessing stage prepares the dataset for machine learning algorithms.

Implemented techniques include:

- Handling missing values
- Removing duplicate records
- Separating numerical and categorical features
- Median imputation for numerical variables
- Most-frequent imputation for categorical variables
- Numerical feature scaling
- One-Hot Encoding for categorical variables

Scikit-learn's `Pipeline` and `ColumnTransformer` are used to organize preprocessing operations and maintain consistency between training and prediction.

## 🛠️ Feature Engineering

Feature engineering helps create additional information from existing variables.

### Vehicle Age

A new feature is generated using the manufacturing year:

```python
Vehicle Age = Reference Year - Manufacturing Year
```

This feature represents the age of each vehicle and provides an additional variable for analyzing price depreciation.

## 🤖 Machine Learning Models

Three regression approaches are implemented and compared.

### 1. Linear Regression

A baseline regression algorithm used to model linear relationships between input features and selling prices.

### 2. Ridge Regression

A regularized linear regression algorithm that applies L2 regularization to control coefficient magnitude and help reduce overfitting.

### 3. Polynomial Regression with Ridge

Polynomial features are generated to capture nonlinear relationships. Ridge regularization is applied to help control model complexity.

### 🎛️ Hyperparameter Tuning

`GridSearchCV` is used to investigate suitable hyperparameter combinations for the polynomial Ridge model.

Cross-validation is incorporated into the tuning process to support more reliable model selection.

## 📈 Model Evaluation

The models are evaluated using standard regression metrics.

| Metric   | Description                  |
| -------- | ---------------------------- |
| MAE      | Mean Absolute Error          |
| MSE      | Mean Squared Error           |
| RMSE     | Root Mean Squared Error      |
| R² Score | Coefficient of Determination |

### Evaluation Techniques

- Training and testing evaluation
- Cross-validation
- Actual vs. Predicted comparison
- Residual analysis
- Regression metric comparison

These evaluation methods help assess prediction accuracy and understand model errors.

## 💻 Technologies & Libraries

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3776AB?style=for-the-badge\&logo=python\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white](https://img.shields.io/badge/NumPy-013243?style=for-the-badge\&logo=numpy\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white](https://img.shields.io/badge/Pandas-150458?style=for-the-badge\&logo=pandas\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge\&logo=python\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge\&logo=python\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge\&logo=scikitlearn\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge\&logo=jupyter\&logoColor=white)" /> \</p>

| Technology       | Purpose                   |
| ---------------- | ------------------------- |
| Python           | Programming language      |
| NumPy            | Numerical computations    |
| Pandas           | Data manipulation         |
| Matplotlib       | Data visualization        |
| Seaborn          | Statistical visualization |
| Scikit-learn     | Machine learning          |
| Jupyter Notebook | Interactive development   |

## 📂 Project Structure

```text
car-price-prediction/
│
├── 📓 car_price_prediction.ipynb
├── 📊 cardata.csv
├── 📄 README.md
└── 📦 requirements.txt
```

## 🚀 Installation & Usage

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/aghamohammadrafipardis-tech/car-price-prediction.git
```

### 2️⃣ Navigate to the Project Directory

```bash
cd car-price-prediction
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5️⃣ Run the Project

Open `car_price_prediction.ipynb` and execute the notebook cells sequentially.

Make sure `cardata.csv` is available in the project directory.

## 🧠 Skills Demonstrated

- 🐍 Python Programming
- 📊 Data Analysis
- 🔍 Exploratory Data Analysis
- 🧹 Data Cleaning
- 🔄 Data Preprocessing
- 🛠️ Feature Engineering
- 🤖 Supervised Machine Learning
- 📈 Regression Algorithms
- 🎛️ Hyperparameter Optimization
- 🔁 Cross-Validation
- 📉 Model Evaluation
- 📊 Data Visualization
- 🧩 Scikit-learn Pipelines

## ⚠️ Limitations

- The dataset contains a relatively limited number of records.
- Available features may not represent every factor influencing used-car prices.
- Regional market differences and changing economic conditions are not explicitly modeled.
- Model performance depends on dataset quality and representativeness.
- Predictions should be considered estimates rather than guaranteed market prices.

## 🔮 Future Improvements

- 📥 Collecting larger and more diverse datasets.
- 🚘 Adding additional vehicle specifications.
- 🌳 Investigating Random Forest and Gradient Boosting.
- 🧪 Exploring additional feature selection techniques.
- 🎛️ Performing more extensive hyperparameter optimization.
- 🌐 Developing an interactive prediction interface.
- 🚀 Deploying the model as a web application or API.
- 📊 Monitoring model performance with new market data.

## 👩‍💻 Author

**Pardis Aghamohammadrafi**

---

\<p align="center">
&#x20; \<b>🚗 Turning Vehicle Data into Meaningful Price Predictions with Machine Learning\</b>
\</p>

\<p align="center">
&#x20; ⭐ If you find this project interesting, consider giving it a star!
\</p>
