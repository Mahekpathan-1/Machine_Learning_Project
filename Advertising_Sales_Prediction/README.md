# Advertising Sales Prediction using Linear Regression

## Project Overview
This project implements a Machine Learning model using **Linear Regression** to predict product sales based on advertising expenditure across three different advertising platforms: TV, Radio, and Newspaper.

The model learns the relationship between advertising budgets and sales to predict future sales values.

## Author
**Mahek Firoj Pathan**

## Algorithm Used
- Linear Regression

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset Information
**Dataset Name:** Advertising.csv

The dataset contains advertising expenditure and corresponding sales data.

| Feature | Description |
|---|---|
| TV | Advertising budget spent on TV |
| Radio | Advertising budget spent on Radio |
| Newspaper | Advertising budget spent on Newspaper |
| Sales | Product sales (Target Variable) |

## Project Structure

```text
Advertising_Sales_Prediction/
│
├── Linear_Regression.py
├── Advertising.csv
└── README.md
```

## Machine Learning Workflow

1. Load the dataset using Pandas.
2. Remove unwanted columns.
3. Check missing values.
4. Perform statistical analysis.
5. Perform correlation analysis.
6. Separate independent and dependent variables.
7. Split the dataset into training and testing sets.
8. Create and train the Linear Regression model.
9. Predict sales using test data.
10. Evaluate model performance.
11. Display model coefficients and intercept.

## Model Evaluation Metrics

The model performance is evaluated using:

- **Mean Squared Error (MSE):** Measures the average squared difference between