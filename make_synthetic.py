"""SYNTHETIC STAND-IN with the same schema/failure rules as AI4I 2020. Used ONLY to test the pipeline offline.
Never report results from this file as results on the real dataset."""
import numpy as np, pandas as pd
def generate(n=10000, seed=0):
    r = np.random.default_rng(seed)
    typ = r.choice(["L", "M", "H"], n, p=[.6, .3, .1])
    air = r.normal(300, 2, n)
    proc = air + 10 + r.normal(0, 1, n)
    rpm = 1168 + r.gamma(4, 92, n)
    torq = np.clip(r.normal(6500, 1050, n) * 60 / (2 * np.pi * rpm), 3.8, 76.6)
    wear = np.floor(r.uniform(0, 255, n) * np.where(typ == "L", .75, np.where(typ == "M", .85, 1)))
    power = torq * rpm * 2 * np.pi / 60
    thr = np.where(typ == "L", 11000, np.where(typ == "M", 12000, 13000))
    twf = ((wear >= 200) & (wear <= 240) & (r.random(n) < .12)).astype(int)
    hdf = (((proc - air) < 8.6) & (rpm < 1380)).astype(int)
    pwf = ((power < 3500) | (power > 9000)).astype(int)
    osf = (wear * torq > thr).astype(int)
    rnf = (r.random(n) < .001).astype(int)
    fail = ((twf + hdf + pwf + osf + rnf) > 0).astype(int)
    return pd.DataFrame({"UDI": np.arange(1, n + 1), "Product ID": [f"{t}{i+10000}" for i, t in enumerate(typ)],
        "Type": typ, "Air temperature [K]": air.round(1), "Process temperature [K]": proc.round(1),
        "Rotational speed [rpm]": rpm.astype(int), "Torque [Nm]": torq.round(1), "Tool wear [min]": wear.astype(int),
        "Machine failure": fail, "TWF": twf, "HDF": hdf, "PWF": pwf, "OSF": osf, "RNF": rnf})
if __name__ == "__main__":
    d = generate(); d.to_csv("data/synthetic_standin.csv", index=False); print(d.shape, "failure rate", d["Machine failure"].mean().round(4))
    print(d[["TWF","HDF","PWF","OSF","RNF"]].sum().to_dict())
