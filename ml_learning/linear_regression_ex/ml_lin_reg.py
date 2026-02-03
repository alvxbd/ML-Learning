# =========================
# 1. Import libraries
# =========================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# =========================
# 2. Load CSV data
# =========================
data = pd.read_csv("data_noisy.csv")

print("First 5 rows:")
print(data.head())


# =========================
# 3. Separate features and target
# =========================
X = data.drop("output_force", axis=1)   # inputs
y = data["output_force"]                # output

print("\nFeatures:")
print(X.columns)


# =========================
# 4. Train-test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)


# =========================
# 5. Feature scaling
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =========================
# 6. Train ML model
# =========================
model = LinearRegression()
model.fit(X_train_scaled, y_train)


# =========================
# 7. Evaluate model
# =========================
y_pred = model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel performance:")
print("Mean Squared Error:", mse)
print("R² Score:", r2)


# =========================
# 8. Make a new prediction
# =========================
new_sample = pd.DataFrame(
    [[22, 7.5, 42]],
    columns=X.columns
)

new_sample_scaled = scaler.transform(new_sample)
prediction = model.predict(new_sample_scaled)

print("Predicted output force:", prediction[0])