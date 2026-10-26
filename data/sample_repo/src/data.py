import pandas as pd

def summarize(csv_path: str) -> dict:
    df = pd.read_csv(csv_path)
    return {"rows": len(df), "cols": list(df.columns), "mean": df.select_dtypes("number").mean().to_dict()}
