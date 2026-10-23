"""Create a reproducible, explicitly synthetic student performance dataset."""
import numpy as np
import pandas as pd
from config import DATA_DIR, SAMPLE_DATA_PATH

def generate(path=SAMPLE_DATA_PATH, rows=180, seed=17):
    rng = np.random.default_rng(seed)
    x = rng.uniform(25, 98, size=(rows, 5))
    noise = rng.normal(0, 6, rows)
    target = np.clip(.20*x[:,0] + .20*x[:,1] + .20*x[:,2] + .12*x[:,3] + .28*x[:,4] + noise, 0, 100)
    data = pd.DataFrame(x, columns=["cla1", "cla2", "assignment", "attendance", "previous_score"])
    data["final_score"] = target.round(1)
    data.insert(0, "student_name", [f"Synthetic Student {i+1:03}" for i in range(rows)])
    data.insert(1, "record_type", "SYNTHETIC DEMONSTRATION DATA")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return path

if __name__ == "__main__": print(generate())
