import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
import joblib

np.random.seed(42)

n_samples = 1200

# Cluster 0
c0 = pd.DataFrame({
    "Angle": np.random.normal(47,1.5,n_samples),
    "Weight": np.random.normal(10,3,n_samples),
    "HoldTime": np.random.normal(4,1,n_samples),
    "Carryback": np.random.normal(10,3,n_samples)
})

# Cluster 1
c1 = pd.DataFrame({
    "Angle": np.random.normal(51,1.5,n_samples),
    "Weight": np.random.normal(45,8,n_samples),
    "HoldTime": np.random.normal(7,1.5,n_samples),
    "Carryback": np.random.normal(45,8,n_samples)
})

# Cluster 2
c2 = pd.DataFrame({
    "Angle": np.random.normal(54,1,n_samples),
    "Weight": np.random.normal(95,15,n_samples),
    "HoldTime": np.random.normal(10,2,n_samples),
    "Carryback": np.random.normal(95,15,n_samples)
})

# Cluster 3
c3 = pd.DataFrame({
    "Angle": np.random.normal(55,0.5,n_samples),
    "Weight": np.random.normal(150,20,n_samples),
    "HoldTime": np.random.normal(12,1,n_samples),
    "Carryback": np.random.normal(150,20,n_samples)
})

df = pd.concat(
    [c0,c1,c2,c3],
    ignore_index=True
)

df.to_csv(
    "synthetic_dump_data.csv",
    index=False
)

X = df[
[
'Angle',
'Weight',
'HoldTime',
'Carryback'
]
]

gmm = GaussianMixture(
    n_components=4,
    random_state=42
)

gmm.fit(X)

joblib.dump(
    gmm,
    "gmm_model.pkl"
)

print("Model Trained Successfully")