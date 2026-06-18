import serial
import pandas as pd
import joblib
import os

from datetime import datetime

gmm = joblib.load(
    "gmm_model.pkl"
)

lookup = pd.read_csv(
    "lookup.csv"
)

ser = serial.Serial(
    'COM5',
    9600,
    timeout=1
)

print(
    "SMARTCARRY ONLINE..."
)

if not os.path.exists(
    "history.csv"
):

    pd.DataFrame(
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
    ).to_csv(
        "history.csv",
        index=False
    )

prev_carryback = None

cycle_count = 0

while True:

    try:

        line = ser.readline().decode().strip()

        if not line:
            continue

        angle,weight,holdtime = map(
            float,
            line.split(',')
        )

        cycle_count += 1

        carryback = weight

        if prev_carryback is not None:

            delta_slope = (
                carryback -
                prev_carryback
            )

        else:

            delta_slope = -10

        sample = [[

            angle,
            weight,
            holdtime,
            carryback

        ]]

        cluster = int(
            gmm.predict(
                sample
            )[0]
        )

        if (
            abs(delta_slope) < 1.5
            and cycle_count > 2
        ):

            decision = "99"

            action = (
                "Optimization Saturated."
                " Proceed To Wash Bay"
            )

            target_angle = angle

            target_hold = holdtime

            cycle_count = 0

            prev_carryback = None

        else:

            result = lookup[
                lookup["Cluster"]
                ==
                cluster
            ]

            decision = str(
                result.iloc[0]["DecisionID"]
            )

            action = str(
                result.iloc[0]["Action"]
            )

            target_angle = float(
                result.iloc[0]["Angle"]
            )

            target_hold = float(
                result.iloc[0]["HoldTime"]
            )

            prev_carryback = carryback

        print()

        print(
            "="*50
        )

        print(
            "Cycle:",
            cycle_count
        )

        print(
            "Angle:",
            angle
        )

        print(
            "Weight:",
            weight
        )

        print(
            "Hold:",
            holdtime
        )

        print(
            "Carryback:",
            carryback
        )

        print(
            "Delta:",
            round(
                delta_slope,
                2
            )
        )

        print(
            "Cluster:",
            cluster
        )

        print(
            "Decision:",
            decision
        )

        print(
            "Action:",
            action
        )

        print(
            "Recommended Angle:",
            target_angle
        )

        print(
            "Recommended Hold:",
            target_hold
        )

        print(
            "="*50
        )

        pd.DataFrame([{

            "Timestamp":
            datetime.now(),

            "Angle":
            angle,

            "Weight":
            weight,

            "HoldTime":
            holdtime,

            "Carryback":
            carryback,

            "Cluster":
            cluster,

            "DecisionID":
            decision,

            "Action":
            action

        }]).to_csv(

            "history.csv",

            mode="a",

            header=False,

            index=False

        )

    except Exception as e:

        print(
            "ERROR:",
            e
        )