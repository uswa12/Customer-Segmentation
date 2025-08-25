import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from sklearn.cluster import KMeans
#load dataset
df=pd.read_csv('Mall_Customers.csv')

#load only relevant columns
X=df[['Annual Income (k$)','Spending Score (1-100)']]
print(df.head())
#scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


wcss = []  # Within-cluster sum of squares

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS")
plt.title("Elbow Method - Optimal k")
plt.show()


kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

print(df.head())


plt.figure(figsize=(8,6))
sns.scatterplot(
    data=df, 
    x='Annual Income (k$)', 
    y='Spending Score (1-100)', 
    hue='Cluster', 
    palette='Set1', 
    s=100
)
plt.title('Customer Segments')
plt.show()
