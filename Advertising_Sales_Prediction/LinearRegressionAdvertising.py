
# ============================================================================
# Project Name : Advertising Sales Prediction using Linear Regression
# Author       : Mahek Firoj Pathan
# Description  : Predict product sales based on advertising expenditure
#                on TV, Radio, and Newspaper using Linear Regression.
#
# Input        : Advertising.csv
# Output       : Predicted Sales, Model Evaluation Metrics,
#                Coefficients and Intercept.
#
# Algorithm    : Linear Regression
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


# ============================================================================
# Function Name : MarvellousRegression
# Description   : Load the dataset, perform data analysis, train the
#                 Linear Regression model and evaluate its performance.
# Input         : Datapath (CSV file path)
# Output        : Trained model predictions and evaluation metrics.
# ============================================================================

def MarvellousRegression(Datapath):

    Border = "-" * 60

    # ------------------------------------------------------------------------
    # Step 1 : Load the Dataset
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 1 : Load the Dataset")
    print(Border)

    df = pd.read_csv(Datapath)

    print(df.head())


    # ------------------------------------------------------------------------
    # Step 2 : Remove Unwanted Columns
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 2 : Remove Unwanted Columns")
    print(Border)

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    print(df.head())


    # ------------------------------------------------------------------------
    # Step 3 : Check Missing Values
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 3 : Check Missing Values")
    print(Border)

    print("Total Missing Values:")
    print(df.isnull().sum())


    # ------------------------------------------------------------------------
    # Step 4 : Statistical Summary
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 4 : Statistical Summary")
    print(Border)

    print(df.describe())


    # ------------------------------------------------------------------------
    # Step 5 : Correlation Analysis
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 5 : Correlation Analysis")
    print(Border)

    print(df.corr())


    # ------------------------------------------------------------------------
    # Step 6 : Separate Independent and Dependent Variables
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 6 : Separate Independent and Dependent Variables")
    print(Border)

    X = df[["TV", "radio", "newspaper"]]
    Y = df["sales"]

    print("Independent Variables:")
    print(X.head())

    print("Dependent Variable:")
    print(Y.head())


    # ------------------------------------------------------------------------
    # Step 7 : Split the Dataset into Training and Testing Data
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 7 : Split the Dataset")
    print(Border)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y,
        test_size=0.2,
        random_state=42
    )

    print("Training Data:", X_train.shape)
    print("Testing Data :", X_test.shape)


    # ------------------------------------------------------------------------
    # Step 8 : Create and Train the Linear Regression Model
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 8 : Create and Train the Model")
    print(Border)

    model = LinearRegression()

    model.fit(X_train, Y_train)

    print("Linear Regression Model Trained Successfully!")


    # ------------------------------------------------------------------------
    # Step 9 : Test the Model and Make Predictions
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 9 : Test the Model")
    print(Border)

    Y_pred = model.predict(X_test)

    print("Expected Answers:")
    print(Y_test[:3])

    print("Predicted Answers:")
    print(Y_pred[:3])


    # ------------------------------------------------------------------------
    # Step 10 : Evaluate Model Performance
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 10 : Evaluate Model Performance")
    print(Border)

    MSE = mean_squared_error(Y_test, Y_pred)

    RMSE = np.sqrt(MSE)

    R2 = r2_score(Y_test, Y_pred)

    print("Mean Squared Error (MSE) :", MSE)
    print("Root Mean Squared Error (RMSE) :", RMSE)
    print("R2 Score :", R2)


    # ------------------------------------------------------------------------
    # Step 11 : Display Model Coefficients and Intercept
    # ------------------------------------------------------------------------

    print(Border)
    print("Step 11 : Display Model Coefficients and Intercept")
    print(Border)

    print("TV Coefficient :", model.coef_[0])
    print("Radio Coefficient :", model.coef_[1])
    print("Newspaper Coefficient :", model.coef_[2])

    print("Intercept :", model.intercept_)


# ============================================================================
# Entry Point Function
# ============================================================================

def main():

    MarvellousRegression("Advertising.csv")


# ============================================================================
# Starter
# ============================================================================

if __name__ == "__main__":
    main()

# ============================================================================
# End of Program
# ============================================================================
