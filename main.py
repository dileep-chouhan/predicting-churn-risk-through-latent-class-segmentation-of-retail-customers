import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
n_customers = 500
# Generate synthetic customer data
data = {
    'Recency': np.random.randint(1, 365, n_customers),  # Days since last purchase
    'Frequency': np.random.poisson(lam=5, size=n_customers),  # Number of purchases
    'MonetaryValue': np.random.exponential(scale=100, size=n_customers), # Average purchase value
    'Age': np.random.randint(18, 70, n_customers),
    'Gender': np.random.choice(['Male', 'Female'], size=n_customers),
    'Churn': np.random.binomial(1, 0.2, n_customers) # 20% churn rate
}
df = pd.DataFrame(data)
# --- 2. Data Preprocessing ---
# Scale numerical features for clustering
scaler = StandardScaler()
numerical_features = ['Recency', 'Frequency', 'MonetaryValue', 'Age']
df[numerical_features] = scaler.fit_transform(df[numerical_features])
# One-hot encode Gender
df = pd.get_dummies(df, columns=['Gender'], drop_first=True)
# --- 3. Latent Class Segmentation (Clustering) ---
# Apply Gaussian Mixture Model for customer segmentation
gmm = GaussianMixture(n_components=3, random_state=42) # Experiment with different numbers of components
gmm.fit(df.drop('Churn', axis=1))
df['Segment'] = gmm.predict(df.drop('Churn', axis=1))
# --- 4. Churn Analysis by Segment ---
churn_by_segment = df.groupby('Segment')['Churn'].mean()
print("Churn Rate by Segment:\n", churn_by_segment)
# --- 5. Visualization ---
plt.figure(figsize=(8, 6))
sns.barplot(x=churn_by_segment.index, y=churn_by_segment.values)
plt.title('Churn Rate by Customer Segment')
plt.xlabel('Customer Segment')
plt.ylabel('Churn Rate')
plt.savefig('churn_by_segment.png')
print("Plot saved to churn_by_segment.png")
plt.figure(figsize=(10, 6))
sns.scatterplot(x='MonetaryValue', y='Frequency', hue='Segment', data=df, palette='viridis')
plt.title('Customer Segments based on Monetary Value and Frequency')
plt.xlabel('Monetary Value (Scaled)')
plt.ylabel('Frequency (Scaled)')
plt.savefig('customer_segments.png')
print("Plot saved to customer_segments.png")