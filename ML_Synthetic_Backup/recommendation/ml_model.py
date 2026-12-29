import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# Load learning interaction data
data = pd.read_csv("data/learning_interactions.csv")


# Create target
data["learning_gain"] = (
    data["score_after"] - data["score_before"]
)


# Features
X = data[
    [
        "score_before",
        "attempts",
        "time_spent",
        "completed"
    ]
]


# Target
y = data["learning_gain"]


# Split data into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)


print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# Create ML model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# Train model
model.fit(X_train, y_train)

print("\nML model trained successfully!")


# Predict on unseen test data
predictions = model.predict(X_test)


# Calculate error
mae = mean_absolute_error(
    y_test,
    predictions
)


print("\nModel Evaluation")
print("----------------")
print("Mean Absolute Error:", mae)


# Display actual vs predicted
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

print("\nActual vs Predicted")
print(results)