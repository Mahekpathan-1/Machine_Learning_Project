
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# -------------------------------------------------------------
# Project Name : Mall Customer Segmentation
# Algorithm    : K-Means Clustering
# Author       : Mahek Firoj Pathan
# Description  : Segment mall customers based on their annual
#                income and spending score using K-Means.
# -------------------------------------------------------------


# -------------------------------------------------------------
# Function Name : LoadData
# Description   : Load the dataset from CSV file
# Input         : File name
# Output        : DataFrame
# -------------------------------------------------------------

def LoadData():
    
    df = pd.read_csv("Mall_Customers.csv")
    
    print("Dataset Loaded Successfully")
    print("\nFirst Five Records:")
    print(df.head())
    
    return df


# -------------------------------------------------------------
# Function Name : ExploreData
# Description   : Display dataset information and missing values
# Input         : DataFrame
# Output        : None
# -------------------------------------------------------------

def ExploreData(df):
    
    print("\nDataset Information:")
    print(df.info())
    
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    print("\nDataset Shape:", df.shape)


# -------------------------------------------------------------
# Function Name : SelectFeatures
# Description   : Select Annual Income and Spending Score
# Input         : DataFrame
# Output        : Selected Features
# -------------------------------------------------------------

def SelectFeatures(df):
    
    X = df[["AnnualIncome", "SpendingScore"]]
    
    print("\nSelected Features:")
    print(X.head())
    
    return X


# -------------------------------------------------------------
# Function Name : ScaleData
# Description   : Standardize the selected features
# Input         : Feature DataFrame
# Output        : Scaled Data
# -------------------------------------------------------------

def ScaleData(X):
    
    scaler = StandardScaler()
    
    X_scaled = scaler.fit_transform(X)
    
    print("\nScaled Data:")
    print(X_scaled[:5])
    
    return X_scaled


# -------------------------------------------------------------
# Function Name : FindOptimalClusters
# Description   : Find optimal number of clusters using Elbow
#                 Method
# Input         : Scaled Data
# Output        : WCSS Values
# -------------------------------------------------------------

def FindOptimalClusters(X_scaled):
    
    WCSS = []
    
    for k in range(1, 11):
        
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )
        
        model.fit(X_scaled)
        
        WCSS.append(model.inertia_)
    
    print("\nWCSS Values:")
    
    for i in range(len(WCSS)):
        print(f"{i+1}: {WCSS[i]}")
    
    # Elbow Method Visualization
    
    plt.plot(range(1, 11), WCSS, marker="o")
    
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("WCSS")
    plt.title("Elbow Method for Optimal K")
    
    plt.grid(True)
    plt.show()
    
    return WCSS


# -------------------------------------------------------------
# Function Name : ApplyKMeans
# Description   : Apply K-Means clustering algorithm
# Input         : Scaled Data, DataFrame
# Output        : DataFrame with cluster labels
# -------------------------------------------------------------

def ApplyKMeans(X_scaled, df):
    
    model = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )
    
    clusters = model.fit_predict(X_scaled)
    
    df["Cluster"] = clusters
    
    print("\nDataset with Cluster Labels:")
    print(df.head(100))
    
    return df, model


# -------------------------------------------------------------
# Function Name : VisualizeClusters
# Description   : Visualize customer segments
# Input         : Scaled Data, Cluster Labels, Model
# Output        : Cluster Visualization
# -------------------------------------------------------------

def VisualizeClusters(X_scaled, clusters, model):
    
    plt.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=clusters,
        cmap="viridis",
        s=50
    )
    
    plt.scatter(
        model.cluster_centers_[:, 0],
        model.cluster_centers_[:, 1],
        color="red",
        marker="X",
        s=200,
        label="Centroids"
    )
    
    plt.xlabel("Annual Income (Scaled)")
    plt.ylabel("Spending Score (Scaled)")
    plt.title("Mall Customer Segmentation")
    
    plt.legend()
    plt.grid(True)
    plt.show()


# -------------------------------------------------------------
# Function Name : main
# Description   : Main function of the project
# -------------------------------------------------------------

def main():
    
    # Step 1: Load Dataset
    
    df = LoadData()
    
    # Step 2: Explore Dataset
    
    ExploreData(df)
    
    # Step 3: Feature Selection
    
    X = SelectFeatures(df)
    
    # Step 4: Feature Scaling
    
    X_scaled = ScaleData(X)
    
    # Step 5: Find Optimal Clusters
    
    FindOptimalClusters(X_scaled)
    
    # Step 6: Apply K-Means Clustering
    
    df, model = ApplyKMeans(X_scaled, df)
    
    # Step 7: Visualize Clusters
    
    VisualizeClusters(
        X_scaled,
        df["Cluster"],
        model
    )


# -------------------------------------------------------------
# Entry Point
# -------------------------------------------------------------

if __name__ == "__main__":
    main()
