# Mall Customer Segmentation Using K-Means Clustering

## Project Overview

This project is a Machine Learning-based Mall Customer Segmentation system that groups customers into different segments based on their Annual Income and Spending Score.

The project uses the K-Means Clustering algorithm, an unsupervised machine learning technique, to identify customer groups with similar purchasing and spending behavior.

The Elbow Method is used to determine the optimal number of clusters, and data visualization is used to display the customer segments.

## Author

**Mahek Firoj Pathan**

## Algorithm Used

### 1. K-Means Clustering

K-Means is an unsupervised machine learning algorithm that divides data points into a specified number of clusters based on their similarity.

In this project, K-Means groups mall customers according to:
- Annual Income
- Spending Score

### 2. Elbow Method

The Elbow Method helps determine the optimal number of clusters.

It uses WCSS (Within-Cluster Sum of Squares) to measure the variation within clusters.

The optimal number of clusters is estimated by identifying the elbow point in the graph.

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Machine Learning
- Unsupervised Learning

## Dataset Information

**Dataset Name:** Mall_Customers.csv

The dataset contains customer information, including:

- CustomerID
- Gender
- Age
- AnnualIncome
- SpendingScore

### Features Selected

For clustering, the following two features are selected:

1. AnnualIncome
2. SpendingScore

## Project Workflow

1. Load the Mall Customers dataset.
2. Explore the dataset and check missing values.
3. Select Annual Income and Spending Score features.
4. Apply StandardScaler for feature scaling.
5. Use the Elbow Method to find the optimal number of clusters.
6. Apply the K-Means Clustering algorithm.
7. Assign cluster labels to customers.
8. Visualize customer segments using a scatter plot.

## Project Structure

```text
Mall_Customer_Segmentation/
│
├── Mall_Customer_Segmentation.py
├── Mall_Customers.csv
└── README.md
```

## Installation

Install the required Python libraries:

```bash
pip install pandas matplotlib scikit-learn
```

## How to Run the Project

**Step 1:** Clone the repository.

```bash
git clone YOUR_REPOSITORY_URL
```

**Step 2:** Open the project folder.

**Step 3:** Run the Python file.

```bash
python Mall_Customer_Segmentation.py
```

## Output

The project generates the following outputs:

1. Dataset information and missing value details.
2. Scaled customer data.
3. WCSS values for different cluster counts.
4. Elbow Method graph.
5. Customer cluster labels.
6. Customer Segmentation scatter plot with cluster centroids.

## Applications

- Customer behavior analysis.
- Targeted marketing strategies.
- Customer group identification.
- Personalized product recommendations.
- Business decision-making.

## Conclusion

This project demonstrates how K-Means Clustering can be used to segment mall customers based on their annual income and spending behavior.

By identifying different customer groups, businesses can better understand customer preferences and develop effective marketing strategies.