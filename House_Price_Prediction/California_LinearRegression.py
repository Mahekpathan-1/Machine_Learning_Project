
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

#-------------------------------------------------------------
# Step 1 : Load the data
#-------------------------------------------------------------

df = pd.read_csv("california_housing.csv")

print("Shape of Dataset :", df.shape)

print("First few records :")
print(df.head())

#-------------------------------------------------------------
# Step 2 : Separate features and labels
#-------------------------------------------------------------

X = df.drop("target", axis=1)

Y = df["target"]

print("X shape :", X.shape)
print("Y shape :", Y.shape)

#-------------------------------------------------------------
# Step 3 : Split dataset for training and testing
#-------------------------------------------------------------

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

print("Training data shape :", X_train.shape)
print("Testing data shape :", X_test.shape)

#-------------------------------------------------------------
# Step 4 : Create the model
#-------------------------------------------------------------

model = LinearRegression()

#-------------------------------------------------------------
# Step 5 : Train the model
#-------------------------------------------------------------

model = model.fit(X_train, Y_train)

print("Linear Regression Model trained successfully")

#-------------------------------------------------------------
# Step 6 : Test the model
#-------------------------------------------------------------

Y_pred = model.predict(X_test)

#-------------------------------------------------------------
# Step 7 : Evaluate the model
#-------------------------------------------------------------

print("Mean Absolute Error :", mean_absolute_error(Y_test, Y_pred))

print("Mean Squared Error :", mean_squared_error(Y_test, Y_pred))

print("R2 Score :", r2_score(Y_test, Y_pred))

#-------------------------------------------------------------
# Step 8 : Visualize Actual vs Predicted Prices
#-------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.scatter(Y_test, Y_pred)

plt.xlabel("Actual House Prices")

plt.ylabel("Predicted House Prices")

plt.title("Actual vs Predicted House Prices")

plt.grid(True)

plt.show()

#-------------------------------------------------------------
# Step 9 : Display Model Coefficients
#-------------------------------------------------------------

print("Model Intercept :", model.intercept_)

print("Model Coefficients :", model.coef_)

