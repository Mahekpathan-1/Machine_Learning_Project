# Titanic Classification – Machine Learning Project

## Project Overview

The Titanic Classification project is a Machine Learning project that predicts whether a passenger survived or not based on passenger information such as age, gender, passenger class, fare, and embarkation point.

This project implements four different Machine Learning classification algorithms to understand and compare their performance.

## Algorithms Implemented

| Algorithm | Description |
|---|---|
| Logistic Regression | Predicts passenger survival using a logistic function for binary classification. |
| K-Nearest Neighbors (KNN) | Predicts survival based on the nearest data points. |
| Decision Tree | Uses decision rules and conditions to predict passenger survival. |
| Random Forest | Combines multiple decision trees to improve prediction performance. |

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical operations |
| Pandas | Data loading and preprocessing |
| Matplotlib | Data visualization |
| Scikit-learn | Machine Learning model training and evaluation |

## Dataset

**Dataset Name:** TitanicDataset.csv

The dataset contains passenger information, including:

- Passenger Class
- Gender
- Age
- Number of Siblings/Spouses
- Number of Parents/Children
- Ticket Fare
- Embarkation Point
- Survival Status

**Target Variable:** `Survived`

- `0` – Not Survived
- `1` – Survived

## Project Workflow

### 1. Data Loading
- Load the Titanic dataset using Pandas.
- Display the first five records.

### 2. Data Preprocessing
- Remove unnecessary columns.
- Handle missing values using median and mode.
- Convert categorical data into numerical values using One-Hot Encoding.

### 3. Train-Test Splitting
- Split the dataset into training and testing data.
- Training data: 80%
- Testing data: 20%

### 4. Model Training
Train four different Machine Learning classification algorithms:
- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest

### 5. Model Evaluation

Evaluate model performance using:
- Accuracy Score
- Confusion Matrix

## Installation

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib scikit-learn
```

## How to Run

Run each algorithm separately:

**Logistic Regression**
```bash
python Titanic_LogisticRegression.py
```

**K-Nearest Neighbors**
```bash
python Titanic_KNN.py
```

**Decision Tree**
```bash
python Titanic_DecisionTree.py
```

**Random Forest**
```bash
python Titanic_RandomForest.py
```

Make sure the dataset path is correctly specified in each Python program.

## Expected Output

Each algorithm displays:

- Dataset loading confirmation
- Preprocessed dataset
- Model training confirmation
- Model accuracy
- Confusion matrix

## Learning Outcomes

- Understanding supervised Machine Learning.
- Implementing different classification algorithms.
- Performing data preprocessing.
- Understanding model training and testing.
- Evaluating classification models.
- Comparing different Machine Learning algorithms.

## Conclusion

This project demonstrates the implementation of four popular Machine Learning classification algorithms on the Titanic dataset. It provides practical experience in data preprocessing, model training, testing, and performance evaluation.

---

## Author

**Mahek Firoj Pathan**

Machine Learning Enthusiast