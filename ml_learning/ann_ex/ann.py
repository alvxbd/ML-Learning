"""
ANN Regression Example (Mechanical Engineering)
Predict cantilever beam tip deflection from continuous inputs.

Dataset columns:
L   = beam length (m)
b   = beam width (m)
h   = beam thickness/height (m)
E   = Young's modulus (Pa)
P   = end load (N)
rho = density (kg/m^3)   (included as a continuous input, though not needed for static deflection)
T   = temperature (C)    (included; could affect E in real data)
y   = tip deflection (m) (continuous target)

Physics baseline (Euler-Bernoulli):
y = P * L^3 / (3 * E * I), where I = b*h^3/12
We add small noise to emulate measurement/modeling uncertainty.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -----------------------------
# 1) Reproducibility
# -----------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -----------------------------
# 2) Create a mechanical-engineering dataset and save to CSV
# -----------------------------
def generate_beam_deflection_dataset(n_samples: int = 5000, noise_std_frac: float = 0.02) -> pd.DataFrame:
    """
    Generate synthetic cantilever beam deflection data.

    noise_std_frac: standard deviation as a fraction of the true deflection
                    (e.g. 0.02 = 2% noise)
    """
    # Input ranges typical in mechanical design problems
    L = np.random.uniform(0.2, 2.0, size=n_samples)            # m
    b = np.random.uniform(0.01, 0.10, size=n_samples)          # m
    h = np.random.uniform(0.005, 0.08, size=n_samples)         # m
    E = np.random.uniform(50e9, 210e9, size=n_samples)         # Pa (e.g., Al to steel)
    P = np.random.uniform(50.0, 5000.0, size=n_samples)        # N
    rho = np.random.uniform(2600.0, 8000.0, size=n_samples)    # kg/m^3 (Al to steel-ish)
    T = np.random.uniform(-20.0, 120.0, size=n_samples)        # Celsius

    # Second moment of area for rectangular cross-section
    I = (b * h**3) / 12.0

    # Euler-Bernoulli cantilever tip deflection (end load)
    y_true = (P * L**3) / (3.0 * E * I)

    # Add noise to mimic real measurements/unknown effects
    noise = np.random.normal(loc=0.0, scale=noise_std_frac * y_true, size=n_samples)
    y = y_true + noise

    df = pd.DataFrame({
        "L": L, "b": b, "h": h, "E": E, "P": P, "rho": rho, "T": T,
        "y": y
    })
    return df

csv_path = "/Users/alexb-d/Desktop/ML/ml_learning/ann_ex/beam_deflection_dataset.csv"
if not os.path.exists(csv_path):
    df = generate_beam_deflection_dataset(n_samples=5000, noise_std_frac=0.02)
    df.to_csv(csv_path, index=False)
    print(f"Saved dataset to: {csv_path}")
else:
    print(f"Dataset already exists at: {csv_path}")

# -----------------------------
# 3) Load dataset from CSV
# -----------------------------
data = pd.read_csv(csv_path)
print("\nDataset head:")
print(data.head())

# Separate features (X) and target (y)
X = data.drop(columns=["y"]).values
y = data["y"].values

# -----------------------------
# 4) Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)

# -----------------------------
# 5) Scale inputs (important for neural nets)
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 6) Build an ANN regression model
# -----------------------------
model = keras.Sequential([
    layers.Input(shape=(X_train_scaled.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(1)  # linear output for regression
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="mse",
    metrics=[keras.metrics.MeanAbsoluteError(name="mae")]
)

print("\nModel summary:")
model.summary()

# -----------------------------
# 7) Train with early stopping
# -----------------------------
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=200,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

# -----------------------------
# 8) Evaluate on test set
# -----------------------------
y_pred = model.predict(X_test_scaled).reshape(-1)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nTest metrics:")
print(f"MAE  = {mae:.6e} m")
print(f"RMSE = {rmse:.6e} m")
print(f"R^2  = {r2:.6f}")

# -----------------------------
# 9) Plot training curves
# -----------------------------
plt.figure()
plt.plot(history.history["loss"], label="train_loss (MSE)")
plt.plot(history.history["val_loss"], label="val_loss (MSE)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Training Curves")
plt.show()

# -----------------------------
# 10) Predicted vs actual plot
# -----------------------------
plt.figure()
plt.scatter(y_test, y_pred, alpha=0.4)
plt.xlabel("Actual deflection y (m)")
plt.ylabel("Predicted deflection y_hat (m)")
plt.title("Predicted vs Actual")
plt.show()

# -----------------------------
# 11) Save model (optional)
# -----------------------------
model.save("beam_deflection_ann.keras")
print("\nSaved trained model to: beam_deflection_ann.keras")

# -----------------------------
# 12) Example single prediction (optional)
# -----------------------------
example = np.array([[1.2, 0.05, 0.02, 200e9, 1000.0, 7850.0, 25.0]])  # [L,b,h,E,P,rho,T]
example_scaled = scaler.transform(example)
example_pred = model.predict(example_scaled)[0, 0]
print(f"\nExample predicted deflection: {example_pred:.6e} m")