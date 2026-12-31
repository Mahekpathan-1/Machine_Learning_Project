# Wine Classification Using K-Nearest Neighbors (KNN)

## Project Overview

This project implements a Machine Learning classification algorithm called K-Nearest Neighbors (KNN) to classify wine samples based on their chemical properties.

The model analyzes different wine features and predicts the corresponding wine class. It also performs hyperparameter tuning by testing different K values to identify how the number of neighbors affects model accuracy.

## Algorithm Implemented

| Algorithm | Description |
|---|---|
| K-Nearest Neighbors (KNN) | A supervised Machine Learning algorithm that classifies data based on the majority class of its nearest neighboring data points. |

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Dataset loading and data preprocessing |
| Matplotlib | Data visualization |
| Scikit-learn | KNN model training and evaluation |
| StandardScaler | Feature scaling |
| NumPy | Numerical operations |

## Dataset

**Dataset Name:** WinePredictor.csv

The dataset contains chemical properties of wine samples used for classification.

The input features are used to predict the wine category.

**Target Variable:** `Class`

The target variable represents the wine classification category.

## Project Workflow

### 1. Data Loading
- Load the Wine dataset using Pandas.
- Display the first five records.

### 2. Data Cleaning
- Remove rows containing missing values.
- Check dataset shape and total records.

### 3. Feature Selection
- Separate independent variables (X).
- Separate dependent variable (Y).
- Use `Class` as the target variable.

### 4. Train-Test Splitting
- Split the dataset into training and testing data.
- Training data: 80%
- Testing data: 20%
- Use stratified sampling to maintain class distribution.

### 5. Feature Scaling
- Apply StandardScaler.
- Standardize training and testing features.

### 6. Hyperparameter Tuning
- Test K values from 1 to 20.
- Calculate accuracy for each K value.
- Compare model performance.

### 7. Data Visualization
- Display a graph of K values versus accuracy.
- Analyze how different K values affect classification performance.

## Installation

Install the required Python libraries:

```bash
pip install pandas matplotlib scikit-learn
```

## How to Run

Run the Python program:

```bash
python Wine_KNN.py
```

Make sure `WinePredictor.csv` is available in the correct dataset location.

## Expected Output

The program displays:

- Dataset loading confirmation.
- First five dataset records.
- Dataset shape and total records.
- Training and testing data information.
- Feature scaling confirmation.
- Accuracy scores for K values from 1 to 20.
- Graphical representation of K values versus accuracy.

## Learning Outcomes

- Understanding supervised Machine Learning.
- Implementing the KNN classification algorithm.
- Performing data cleaning and preprocessing.
- Understanding feature scaling.
- Learning hyperparameter tuning.
- Evaluating classification accuracy.
- Visualizing model performance using Matplotlib.

## Conclusion

This project demonstrates wine classification using the K-Nearest Neighbors algorithm. It provides practical experience in data preprocessing, feature scaling, hyperparameter tuning, model evaluation, and graphical analysis to understand the impact of different K values on classification accuracy.

---

## Author

**Mahek Firoj Pathan**

Machine Learning Enthusiast