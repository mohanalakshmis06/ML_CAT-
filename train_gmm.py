import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
import joblib

# -------------------------
# Generate Synthetic Data
# -------------------------

n = 5000

angle = np.random.uniform(45, 55, n)

holdtime = np.random.uniform(3, 12, n)

weight = np.random.uniform(0, 300, n)

carryback = weight / ((angle + 1) * (holdtime + 1))

df = pd.DataFrame({
    "Angle": angle,
    "Weight": weight,
    "HoldTime": holdtime,
    "Carryback": carryback
})

# Save dataset
df.to_csv("synthetic_dump_data.csv", index=False)

print("Synthetic dataset created.")

# -------------------------
# Train GMM
# -------------------------

X = df[
    [
        "Angle",
        "Weight",
        "HoldTime",
        "Carryback"
    ]
]

gmm = GaussianMixture(
    n_components=4,
    random_state=42
)

gmm.fit(X)

joblib.dump(gmm, "gmm_model.pkl")

print("GMM Model Saved.")