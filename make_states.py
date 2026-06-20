import pandas as pd
import numpy as np
import os

OUT_DIR = "/Users/shyannhou/Downloads/researchMay2026/outage_LLM"
RAW = os.path.join(OUT_DIR, "eaglei_outages_2025.csv")

STATES = {
    "north_carolina": "North Carolina",
    "michigan": "Michigan",
    "ohio": "Ohio",
    "washington": "Washington",
    "georgia": "Georgia",
    "louisiana": "Louisiana",
}

print("Loading raw data...")
df = pd.read_csv(RAW)
df["run_start_time"] = pd.to_datetime(df["run_start_time"])

for slug, name in STATES.items():
    out = os.path.join(OUT_DIR, f"{slug}_outages_2025_15min.csv")
    if os.path.exists(out):
        print(f"SKIP {slug} (exists)")
        continue

    sub = df[df["state"] == name]
    if sub.empty:
        print(f"WARN no rows for {name}")
        continue

    agg = sub.groupby("run_start_time")["customers_out"].sum().reset_index()
    agg = agg.sort_values("run_start_time").reset_index(drop=True)

    s = agg["customers_out"]
    log_s = np.log1p(s)
    print(f"{slug}: rows={len(agg)}  max={s.max():.0f}  "
          f"kurtosis(raw)={s.kurtosis():.1f}  kurtosis(log1p)={log_s.kurtosis():.2f}  "
          f"skew(log1p)={log_s.skew():.2f}")

    agg.to_csv(out, index=False)
    print(f"  -> {out}")

print("Done.")
