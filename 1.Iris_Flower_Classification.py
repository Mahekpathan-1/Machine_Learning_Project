# ============================================================
# Project Name : Iris Flower Classification
# Algorithm    : Decision Tree Classifier
# Dataset      : Iris Dataset
# ============================================================

# Step 1: Import Required Libraries

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt

# ============================================================
# Step 2: Load Iris Dataset
# ============================================================

def main():

    iris_data = load_iris()

    # Separate Features and Target
    X = iris_data.data
    Y = iris_data.target

    print("Iris Dataset Loaded Successfully!")
    print("Dataset Shape:", X.shape)
    print("Flower Categories:", iris_data.target_names)

# ============================================================
# Step 3: Split Dataset into Training and Testing Data
# ============================================================

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.2,
        random_state=42,
        stratify=Y
    )

# ============================================================
# Step 4: Create Decision Tree Classifier Model
# ============================================================

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=3,
        random_state=42
    )


# ============================================================
# Step 5: Train the Model
# ============================================================

    model.fit(X_train, Y_train)

    print("\nModel Training Completed Successfully!")
    

# ============================================================
# Step 6: Predict Using Testing Data
# ============================================================

    Y_pred = model.predict(X_test)
    

# ============================================================
# Step 7: Calculate Model Accuracy
# ============================================================

    accuracy = accuracy_score(Y_test, Y_pred)

    print("\n========== MODEL ACCURACY ==========")
    print("Accuracy:", accuracy * 100, "%")


# ============================================================
# Step 8: Classification Report
# ============================================================

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            Y_test,
            Y_pred,
            target_names=iris_data.target_names
        )
    )


# ============================================================
# Step 9: Confusion Matrix
# ============================================================


    print("\n========== CONFUSION MATRIX ==========")

    print(confusion_matrix(Y_test, Y_pred))


# ============================================================
# Step 10: Predict a New Flower
# ============================================================

    sample = [[5.1, 3.5, 1.4, 0.2]]

    prediction = model.predict(sample)

    print("\n========== NEW FLOWER PREDICTION ==========")

    print("Predicted Flower:", iris_data.target_names[prediction[0]])
    

# ============================================================
# Step 11: Visualize Decision Tree
# ============================================================

    plt.figure(figsize=(16, 10))

    plot_tree(
        model,
        filled=True,
        rounded=True,
        feature_names=iris_data.feature_names,
        class_names=iris_data.target_names,
        fontsize=10
    )

    plt.title("Iris Flower Classification - Decision Tree Algorithm")

    plt.show()


if __name__ == "__main__":
    main()