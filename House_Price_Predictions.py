import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("house_price_prediction.csv")

# ==========================
# Data Preprocessing
# ==========================

numeric_cols = df.select_dtypes(include=np.number).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# ==========================
# Features & Target
# ==========================

X = df[["Location", "City", "Age_of_House_Years",
        "Area_Sqft", "Balcony", "Floor"]]

y = df["Price_INR"]

# ==========================
# One Hot Encoding
# ==========================

ct = ColumnTransformer(
    transformers=[
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
            ["Location", "City"]
        )
    ],
    remainder="passthrough"
)

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================
# Transform Data
# ==========================

X_train = ct.fit_transform(X_train)
X_test = ct.transform(X_test)

# ==========================
# Models
# ==========================

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42,
        max_depth=10
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

}

results = {}

# ==========================
# Train & Evaluate Models
# ==========================

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results[name] = r2

    print("\n===============================")
    print(name)
    print("===============================")
    print(f"Mean Absolute Error : {mae:.2f}")
    print(f"Mean Squared Error  : {mse:.2f}")
    print(f"R2 Score            : {r2:.4f}")

# # ==========================
# # Best Model
# # ==========================

best_model_name = max(results, key=results.get)

print("\n===================================")
print("Best Model :", best_model_name)
print("===================================")

best_model = models[best_model_name]

# ==========================
# Compare Actual vs Predicted
# ==========================

y_pred = best_model.predict(X_test)

comparison = pd.DataFrame({

    "Actual Price": y_test.values,
    "Predicted Price": y_pred

})

print("\nFirst 10 Predictions\n")
print(comparison.head(10))

# ==========================
# Predict New House
# ==========================

new_data = pd.DataFrame({

    "Location": ["City of Pearls"],
    "City": ["Hyderabad"],
    "Age_of_House_Years": [5],
    "Area_Sqft": [1500],
    "Balcony": [2],
    "Floor": [3]

})

new_data = ct.transform(new_data)

prediction = best_model.predict(new_data)

print("\nPredicted House Price")
print(f"₹ {prediction[0]:,.2f}")

# ==========================
# Visualization
# ==========================

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, color="blue")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="green",
    linewidth=2
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(f"Actual vs Predicted")

plt.grid(True)

plt.show()