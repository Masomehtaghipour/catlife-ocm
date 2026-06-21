import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

data = {
    "Model": ["Baseline", "Catalyst-aware"],
    "R2": [-0.196, 0.152],
    "RMSE": [3.83, 3.22],
}
df = pd.DataFrame(data)

sns.set(style="whitegrid")

fig, ax1 = plt.subplots(figsize=(8, 6))

color_r2 = "tab:blue"
sns.barplot(x="Model", y="R2", data=df, ax=ax1, color=color_r2, alpha=0.7)
ax1.set_ylabel("R2 score", color=color_r2)
ax1.tick_params(axis="y", labelcolor=color_r2)

ax2 = ax1.twinx()
color_rmse = "tab:red"
sns.pointplot(
    x="Model",
    y="RMSE",
    data=df,
    ax=ax2,
    color=color_rmse,
    marker="o",
    linestyles="--",
)
ax2.set_ylabel("RMSE", color=color_rmse)
ax2.tick_params(axis="y", labelcolor=color_rmse)

plt.title("Model performance comparison: baseline vs catalyst-aware")
fig.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()
