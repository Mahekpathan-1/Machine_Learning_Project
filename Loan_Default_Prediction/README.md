# Customer Loan Approval Prediction using Ensemble Learning

## Project Overview

This project is a Machine Learning-based Customer Loan Approval Prediction system that predicts whether a customer's loan application will be approved or rejected.

The project implements two Ensemble Learning approaches: Voting Classifier and Gradient Boosting Classifier to analyze customer information and predict loan approval.

## Algorithms Used

### 1. Voting Classifier

Voting Classifier combines predictions from multiple machine learning algorithms to improve classification performance.

It uses three base algorithms:

- Logistic Regression
- Decision Tree Classifier
- K-Nearest Neighbors (KNN)

Two voting strategies are implemented:

- **Hard Voting:** Predicts the class that receives the majority of votes.
- **Soft Voting:** Predicts the class based on the highest average probability.

### 2. Gradient Boosting Classifier

Gradient Boosting is an Ensemble Learning algorithm that builds multiple decision trees sequentially. Each new tree attempts to correct the errors made by the previous trees.

It combines multiple weak learners to create a strong predictive model.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn

## Dataset Information

**Dataset Name:** Customer_Loan_Approval.csv

The dataset contains customer-related information used to predict loan approval.

**Target Variable:**

- `LoanApproved` – Indicates whether the loan is approved or rejected.

## Project Structure

```text
Customer_Loan_Approval/
│
├── Voting_Classifier.py
├── Gradient_Boosting.py
├── Customer_Loan_Approval.csv
└── README.md
```

## Machine Learning Workflow

### Voting Classifier

1. Load the dataset.
2. Check missing values.
3. Separate independent and dependent variables.
4. Split the dataset into training and testing sets.
5. Apply StandardScaler.
6. Train Logistic Regression.
7. Train Decision Tree Classifier.
8. Train KNN Classifier.
9. Implement Hard Voting Classifier.
10. Implement Soft Voting Classifier.
11. Calculate and compare model accuracy.

### Gradient Boosting Classifier

1. Load the dataset.
2. Check missing values.
3. Separate independent and dependent variables.
4. Split the dataset into training and testing sets.
5. Create Gradient Boosting Classifier.
6. Train the model.
7. Predict loan approval.
8. Calculate model accuracy.
9. Display confusion matrix.
10. Generate classification report.
11. Display feature importance.

## Model Evaluation Metrics

The models are evaluated using:

- **Accuracy Score:** Measures the percentage of correct predictions.
- **Confusion Matrix:** Displays correct and incorrect classification results.
- **Classification Report:** Provides precision, recall, and F1-score.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the Project Folder

```bash
cd Customer_Loan_Approval
```

### 3. Install Required Libraries

```bash
pip install pandas numpy scikit-learn
```

### 4. Run Voting Classifier

```bash
python Voting_Classifier.py
```

### 5. Run Gradient Boosting Classifier

```bash
python Gradient_Boosting.py
```

## Expected Output

The program displays:

**Voting Classifier:**

- Logistic Regression Accuracy
- Decision Tree Accuracy
- KNN Accuracy
- Hard Voting Accuracy
- Soft Voting Accuracy
- Comparison of Hard and Soft Voting

**Gradient Boosting:**

- Predicted Loan Approval
- Model Accuracy
- Confusion Matrix
- Classification Report
- Feature Importance

## Conclusion

This project demonstrates the application of Ensemble Learning techniques for Customer Loan Approval Prediction.

Voting Classifier combines multiple machine learning algorithms using Hard and Soft Voting strategies, whereas Gradient Boosting improves prediction by sequentially training decision trees.

Both approaches demonstrate how Ensemble Learning can be applied to classification problems.

## License

This project is developed for educational and Machine Learning learning purposes.

## Author

**Mahek Firoj Pathan**