import pandas as pd
import pickle
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor

# Load dataset
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df["Price"] = housing.target

# Split features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Define Hyperparameter Grid for Tuning
param_grid = {
    "n_neighbors": [3, 5, 9, 15],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "manhattan"]
}

# Initialize Base KNN Model
knn = KNeighborsRegressor()

# Grid Search with 3-Fold Cross Validation
print("Starting Hyperparameter Tuning...")
grid_search = GridSearchCV(
    estimator=knn,
    param_grid=param_grid,
    cv=3,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

# Get the best estimator
best_model = grid_search.best_estimator_

print("\nOptimal Parameters Found:")
print(grid_search.best_params_)

# Save tuned model and scaler artifacts
pickle.dump(best_model, open("model_knn.pkl", "wb"))
pickle.dump(scaler, open("scaler_knn.pkl", "wb"))

print("\nTuned KNN Regression Model Saved Successfully")
