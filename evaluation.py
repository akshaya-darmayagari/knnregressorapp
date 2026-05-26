import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load artifacts
model = pickle.load(open("model_knn.pkl", "rb"))
scaler = pickle.load(open("scaler_knn.pkl", "rb"))

housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df["Price"] = housing.target

X = df.drop("Price", axis=1)
y = df["Price"]

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_test_scaled = scaler.transform(X_test)
pred = model.predict(X_test_scaled)

print("Tuned Model Configurations:")
print(f"Neighbors (k): {model.n_neighbors}")
print(f"Weights: {model.weights}")
print(f"Distance Metric: {model.metric}")

print("\nPerformance Metrics:")
print("MAE:", mean_absolute_error(y_test, pred))
print("MSE:", mean_squared_error(y_test, pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
print("R2 Score:", r2_score(y_test, pred))

plt.scatter(y_test, pred, alpha=0.3, color="teal")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Tuned KNN Regression: Actual vs Predicted")
plt.show()