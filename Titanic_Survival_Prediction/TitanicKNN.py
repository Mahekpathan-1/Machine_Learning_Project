import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

Border = "-"*40
# Step 1: Load Dataset
#----------------------------------------------------------
# Function Name : LoadData
# Description   : Load the data from CSV
# Input         : Name of CSV file
# Output        : Data Frame
# Author        : Mahek Firoj Pathan
# Date          : 16/08/2026
#----------------------------------------------------------

def LoadData(filename):

    df = pd.read_csv(filename)

    print("Dataset loaded successfully")
    print(df.head())
    
    print(Border)
    return df

# Step 2: Data Preprocessing
#----------------------------------------------------------
# Function Name : PreprocessData
# Description   : Performs data preprocessing
# Input         : Data frame
# Output        : Updated Data frame
# Author        : Mahek Firoj Pathan
# Date          : 16/08/2026
#----------------------------------------------------------

def PreprocessData(df):

    df = df.drop([
        'Passengerid',
        'Zero',
        'name'
    ], errors="ignore")

    # Handle missing values

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    df["Embarked"] = df["Embarked"].fillna(
        df["Embarked"].mode()[0]
    )

    # Convert categorical data into numerical data

    df = pd.get_dummies(
        df,
        columns=["Embarked"],
        drop_first=True,
        dtype=int
    )

    print(df.head())

    print("Data preprocessing completed")

    print(Border)
    return df

# Step 3: Split Data
#----------------------------------------------------------
# Function Name : SplitData
# Description   : Performs data splitting activity
# Input         : Data frame
# Output        : Four subsets for training and testing
# Author        : Mahek Firoj Pathan
# Date          : 16/08/2026
#----------------------------------------------------------

def SplitData(df):

    X = df.drop("Survived", axis=1)
    Y = df["Survived"]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.2,
        random_state=42
    )

    # Feature scaling

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Dataset splitting completed successfully")

    print(Border)
    return X_train, X_test, Y_train, Y_test

    

# Step 4: Train the Model
#----------------------------------------------------------
# Function Name : TrainModel
# Description   : Performs model training using KNN
# Input         : Training features and labels
# Output        : Trained model
# Author        : Mahek Firoj Pathan
# Date          : 16/08/2026
#----------------------------------------------------------

def TrainModel(X_train, Y_train):

    model = KNeighborsClassifier(n_neighbors=5)

    model = model.fit(X_train, Y_train)

    print("KNN Model trained successfully")
    print(Border)
    
    return model

# Step 5: Evaluate Model
#----------------------------------------------------------
# Function Name : EvaluateModel
# Description   : Performs model testing
# Input         : Model, testing data
# Output        : Accuracy and confusion matrix
# Author        : Mahek Firoj Pathan
# Date          : 16/08/2026
#----------------------------------------------------------

def EvaluateModel(model, X_test, Y_test):

    Y_pred = model.predict(X_test)

    Accuracy = accuracy_score(Y_test, Y_pred)

    print("Accuracy is:", Accuracy)

    print("Confusion Matrix:")
    print(confusion_matrix(Y_test, Y_pred))

    print(Border)

# Main Function
#----------------------------------------------------------
# Function Name : main
# Description   : Entry point function
# Input         : None
# Output        : None
# Author        : Mahek Firoj Pathan
# Date          : 16/08/2026
#----------------------------------------------------------

def main():

    # Step 1
    df = LoadData("TitanicDataset.csv")

    # Step 2
    df = PreprocessData(df)

    # Step 3
    X_train, X_test, Y_train, Y_test = SplitData(df)

    # Step 4
    model = TrainModel(X_train, Y_train)

    # Step 5
    EvaluateModel(model, X_test, Y_test)


if __name__ == "__main__":
    main()
