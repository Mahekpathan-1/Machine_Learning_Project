
# ============================================================================
# Project Name : Customer Loan Approval Prediction
# Author       : Mahek Firoj Pathan
# Description  : Predict whether a customer loan should be approved or rejected
#                using Gradient Boosting Classification.
#
# Input        : Customer_Loan_Approval.csv
# Output       : Predicted Loan Approval, Accuracy Score
#
# Algorithm    : Gradient Boosting Classifier
# ============================================================================


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ============================================================================
# Function Name : MarvellousGradientBoosting
# Description   : Load the dataset, perform preprocessing, train the
#                 Gradient Boosting model and evaluate its performance.
# Input         : Datapath (CSV file path)
# Output        : Predicted values and model evaluation metrics.
# ============================================================================

def MarvellousGradientBoosting(Datapath):

    Border = "-" * 60

    # ------------------------------------------------------------------------
    # Step 1 : Load the Dataset
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 1 : Load the Dataset")
    print(Border)

    df = pd.read_csv(Datapath)

    print(df.head())

    print("Shape of Dataset :", df.shape)


    # ------------------------------------------------------------------------
    # Step 2 : Check Missing Values
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 2 : Check Missing Values")
    print(Border)

    print("Missing Values:")
    print(df.isnull().sum())


    # ------------------------------------------------------------------------
    # Step 3 : Separate Independent and Dependent Variables
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 3 : Separate Input and Output Variables")
    print(Border)

    X = df.drop(["LoanApproved"], axis=1)

    Y = df["LoanApproved"]

    print("Independent Variables Shape :", X.shape)
    print("Dependent Variable Shape :", Y.shape)


    # ------------------------------------------------------------------------
    # Step 4 : Split Dataset into Training and Testing Data
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 4 : Split the Dataset")
    print(Border)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.30,
        random_state=42
    )

    print("Training Data :", X_train.shape)
    print("Testing Data :", X_test.shape)

    print("Dataset Splitting Successfully Completed")


    # ------------------------------------------------------------------------
    # Step 5 : Create Gradient Boosting Classifier
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 5 : Create Gradient Boosting Classifier")
    print(Border)

    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )

    print("Gradient Boosting Model Created Successfully")


    # ------------------------------------------------------------------------
    # Step 6 : Train the Model
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 6 : Train the Gradient Boosting Model")
    print(Border)

    model.fit(X_train, Y_train)

    print("Model Trained Successfully")


    # ------------------------------------------------------------------------
    # Step 7 : Test the Model and Make Predictions
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 7 : Test the Model")
    print(Border)

    Y_pred = model.predict(X_test)

    print("Expected Answers:")
    print(Y_test.head())

    print("Predicted Answers:")
    print(Y_pred[:5])


    # ------------------------------------------------------------------------
    # Step 8 : Calculate Model Accuracy
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 8 : Calculate Model Accuracy")
    print(Border)

    accuracy = accuracy_score(Y_test, Y_pred)

    print("Gradient Boosting Accuracy :", accuracy)


    # ------------------------------------------------------------------------
    # Step 9 : Display Confusion Matrix
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 9 : Confusion Matrix")
    print(Border)

    CM = confusion_matrix(Y_test, Y_pred)

    print(CM)


    # ------------------------------------------------------------------------
    # Step 10 : Classification Report
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 10 : Classification Report")
    print(Border)

    print(classification_report(Y_test, Y_pred))


    # ------------------------------------------------------------------------
    # Step 11 : Display Feature Importance
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 11 : Feature Importance")
    print(Border)

    FeatureImportance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    FeatureImportance = FeatureImportance.sort_values(
        by="Importance",
        ascending=False
    )

    print(FeatureImportance)


# ============================================================================
# Entry Point Function
# ============================================================================

def main():

    MarvellousGradientBoosting("Customer_Loan_Approval.csv")


# ============================================================================
# Starter
# ============================================================================

if __name__ == "__main__":
    main()


# ============================================================================
# End of Program
# ============================================================================
