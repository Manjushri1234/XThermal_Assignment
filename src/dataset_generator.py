import pandas as pd
from heat_sink_model import heat_sink_design
import numpy as np

dataset = []

for tdp in range(30, 251, 10):

    for air_velocity in np.arange(0.5, 15.5, 0.5):

        for tim in range(1, 13):

            result = heat_sink_design(
                tdp,
                air_velocity,
                tim
            )

            row = {
                "TDP": tdp,
                "Air_Velocity": air_velocity,
                "TIM_Conductivity": tim,
                "Thermal_Resistance": result["R_total"],
                "Junction_Temperature": result["T_j"]
            }

            dataset.append(row)

df = pd.DataFrame(dataset)

df.to_csv(
    "../data/thermal_dataset.csv",
    index=False
)

print("\nDataset Preview:")
print(df.head())

print("\nDataset Shape:", df.shape)

print(f"\nTotal Samples : {len(df)}")

