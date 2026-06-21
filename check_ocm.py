
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
path = root / "data" / "processed" / "cleaned_ocm_data.xlsx"

print("path:", path)
print("exists:", path.exists())

df = pd.read_excel(path)

print("columns:", df.columns.tolist())
print("len:", len(df))
print(df.head())
