import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Generate synthetic supply chain data
np.random.seed(42)
n_samples = 100

data = {
    'lead_time': np.random.randint(1, 30, n_samples),
    'order_quantity': np.random.randint(10, 100, n_samples),
    'transport_cost': np.random.randint(50, 500, n_samples),
    'storage_capacity': np.random.randint(100, 1000, n_samples),
    'demand_variability': np.random.rand(n_samples),
    'supplier_reliability': np.random.rand(n_samples),
    'bottleneck': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]) # 0: No Bottleneck, 1: Bottleneck
}

df = pd.DataFrame(data)

# Add some correlation (e.g., higher lead time increases bottleneck probability)
df['bottleneck'] = np.where(df['lead_time'] > 20, np.random.choice([0, 1], size=len(df), p=[0.2, 0.8]), df['bottleneck'])
df['bottleneck'] = np.where(df['demand_variability'] > 0.7, np.random.choice([0, 1], size=len(df), p=[0.3, 0.7]), df['bottleneck'])

# Define features (X) and target (y)
X = df[['lead_time', 'order_quantity', 'transport_cost', 'storage_capacity', 'demand_variability', 'supplier_reliability']]
y = df['bottleneck']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a Random Forest Classifier model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Feature Importance
feature_importances = model.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
importance_df = importance_df.sort_values('Importance', ascending=False)

print("\nFeature Importances:\n", importance_df)

# Visualize Feature Importances
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df)
plt.title('Feature Importances for Bottleneck Prediction')
plt.show()

# Example prediction for a new data point
new_data = pd.DataFrame({
    'lead_time': [25],
    'order_quantity': [60],
    'transport_cost': [300],
    'storage_capacity': [500],
    'demand_variability': [0.8],
    'supplier_reliability': [0.6]
})

prediction = model.predict(new_data)
print("\nPrediction for new data point:", prediction[0])

if prediction[0] == 1:
    print("High probability of a bottleneck. Consider optimizing lead time, managing demand variability, and improving supplier reliability.")
else:
    print("Low probability of a bottleneck.")