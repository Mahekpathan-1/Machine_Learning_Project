# Breast Cancer Classification – Ensemble Learning Project

## Project Overview

The Breast Cancer Classification project is a Machine Learning project that predicts whether a breast tumor is **Malignant (Cancerous)** or **Benign (Non-Cancerous)** using different classification algorithms and Ensemble Learning techniques.

This project implements Logistic Regression, Random Forest, and Ensemble Learning methods to compare model performance and understand how combining multiple models can improve prediction results.

## Algorithms Implemented

| Algorithm | Description |
|---|---|
| Logistic Regression | Performs binary classification to predict whether a tumor is malignant or benign. |
| Random Forest | Combines multiple decision trees to make accurate predictions. |
| Bagging | Trains multiple models on different random samples of the dataset and combines their predictions. |
| Boosting | Sequentially trains models to correct errors made by previous models. |
| Hard Voting | Combines predictions from multiple models and selects the class receiving the majority of votes. |
| Soft Voting | Combines predicted probabilities from multiple models and selects the class with the highest average probability. |

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical operations |
| Pandas | Dataset loading and preprocessing |
| Matplotlib | Data visualization |
| Scikit-learn | Machine Learning algorithms and Ensemble Learning |

## Dataset

**Dataset Name:** Breast Cancer Dataset

The dataset contains numerical features extracted from breast cell nuclei.

Some important features include:

- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Symmetry
- Fractal Dimension

**Target Variable:** Diagnosis

- `M` – Malignant (Cancerous)
- `B` – Benign (Non-Cancerous)

## Project Workflow

### 1. Data Loading
- Load the breast cancer dataset using Pandas.
- Display the dataset information and first five records.

### 2. Data Preprocessing
- Handle missing values if required.
- Remove unnecessary columns.
- Separate input features and target variables.
- Apply feature scaling wherever required.

### 3. Train-Test Splitting
- Split the dataset into training and testing data.
- Training data: 80%
- Testing data: 20%

### 4. Model Training

Implement different classification and ensemble learning techniques:

- Logistic Regression
- Random Forest
- Bagging Classifier
- Boosting Classifier
- Hard Voting Classifier
- Soft Voting Classifier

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

Run the Python programs separately according to their algorithm names.

Example:

```bash
python LogisticRegression.py
```

```bash
python RandomForest.py
```

```bash
python Bagging.py
```

```bash
python Boosting.py
```

```bash
python VotingHard.py
```

```bash
python VotingSoft.py
```

## Expected Output

Each algorithm displays:

- Dataset loading confirmation
- Data preprocessing results
- Model training confirmation
- Model accuracy
- Confusion matrix

## Learning Outcomes

- Understanding binary classification.
- Implementing Logistic Regression and Random Forest.
- Understanding Ensemble Learning techniques.
- Learning Bagging and Boosting methods.
- Understanding Hard Voting and Soft Voting.
- Comparing individual models with ensemble models.
- Evaluating Machine Learning model performance.

## Conclusion

This project demonstrates Breast Cancer Classification using traditional Machine Learning algorithms and Ensemble Learning techniques. It provides practical experience in combining multiple models, improving classification performance, and evaluating predictive results.

---

## Author

**Mahek Firoj Pathan**

Machine Learning 