"""Regenerate both synthetic demonstrations without storing a target column."""
from pathlib import Path
import numpy as np

folder = Path(__file__).parent / "examples"
folder.mkdir(exist_ok=True)
rng = np.random.default_rng(42)


def save(filename, header, rows):
    rng.shuffle(rows)
    np.savetxt(folder / filename, rows, header=header, comments="", delimiter=",", fmt="%.3f")


rpm = rng.normal(1800, 110, 570)
normal = np.column_stack((rpm, 64 + (rpm - 1800) * .035 + rng.normal(0, 3, 570),
                          rng.normal(1.8, .32, 570)))
faults = rng.uniform([1240, 79, 3.1], [2270, 96, 6.2], (30, 3))
save("motors.csv", "Speed (rpm),Temperature (C),Vibration (mm per s)", np.vstack((normal, faults)))

payments = rng.lognormal([6.5, 2.2, 1.1], [.65, .6, .42], (950, 3))
unusual = rng.uniform([3000, 28, 12], [11000, 75, 28], (50, 3))
payments[:, 2] = np.round(payments[:, 2])
unusual[:, 2] = np.round(unusual[:, 2])
save("payments.csv", "Amount (INR),Distance (km),Orders in 24h", np.vstack((payments, unusual)))
