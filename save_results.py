import pandas as pd

data = {
    "Model": ["Baseline", "Catalyst-aware"],
    "R2": [-0.196, 0.152],
    "RMSE": [3.83, 3.22]
}

df = pd.DataFrame(data)

df.to_excel("model_comparison.xlsx", index=False)
df.to_csv("model_comparison.csv", index=False, encoding="utf-8-sig")

print("Saved: model_comparison.xlsx")
print("Saved: model_comparison.csv")
