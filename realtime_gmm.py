import serial
import pandas as pd
import joblib
import os
from datetime import datetime

# -------------------------
# Load Model
# -------------------------

gmm = joblib.load("gmm_model.pkl")

# -------------------------
# Lookup Table
# -------------------------

lookup = pd.read_csv("lookup.csv")

# -------------------------
# Arduino COM Port
# -------------------------

ser = serial.Serial(
    'COM5',
    9600,
    timeout=1
)

print("Waiting for Arduino Data...")

# -------------------------
# History File
# -------------------------

if not os.path.exists("history.csv"):

    history = pd.DataFrame(
        columns=[
            "Timestamp",
            "Angle",
            "Weight",
            "HoldTime",
            "Carryback",
            "Cluster",
            "DecisionID",
            "Action"
        ]
    )

    history.to_csv(
        "history.csv",
        index=False
    )

# -------------------------
# Real Time Loop
# -------------------------

while True:

    try:

        line = ser.readline().decode().strip()

        if not line:
            continue

        print("\nReceived:", line)

        angle, weight, holdtime = map(
            float,
            line.split(',')
        )

        carryback = weight / (
            (angle + 1)
            *
            (holdtime + 1)
        )

        sample = [[
            angle,
            weight,
            holdtime,
            carryback
        ]]

        cluster = int(
            gmm.predict(sample)[0]
        )

        result = lookup[
            lookup["Cluster"] == cluster
        ]

        decision = result.iloc[0]["DecisionID"]

        action = result.iloc[0]["Action"]

        target_angle = result.iloc[0]["Angle"]

        target_hold = result.iloc[0]["HoldTime"]

        print("\n==========")
        print("Current Angle :", angle)
        print("Current Weight:", weight)
        print("Current Hold  :", holdtime)

        print("Carryback :", round(carryback, 3))

        print("Cluster :", cluster)

        print("Decision :", decision)

        print("Action :", action)

        print("Recommended Angle :", target_angle)

        print("Recommended Hold :", target_hold)

        print("==========")

        row = pd.DataFrame([{
            "Timestamp": datetime.now(),

            "Angle": angle,

            "Weight": weight,

            "HoldTime": holdtime,

            "Carryback": carryback,

            "Cluster": cluster,

            "DecisionID": decision,

            "Action": action
        }])

        row.to_csv(
            "history.csv",
            mode="a",
            header=False,
            index=False
        )

    except Exception as e:

        print(e)