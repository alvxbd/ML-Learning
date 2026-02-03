import numpy as np
import pandas as pd

## Generate synthetic dataset

np.random.seed(42)

rows = 1000

speed = np.random.uniform(5, 40, rows)
load = np.random.uniform(3, 12, rows)
temperature = np.random.uniform(20, 60, rows)

noise = np.random.normal(0, 15, rows)

output_force = 6 * speed + noise + 60

df = pd.DataFrame({
    "speed": speed,
    "load": load,
    "temperature": temperature,
    "output_force": output_force
})

df.to_csv("data_noisy.csv", index=False)