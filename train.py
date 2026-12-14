import pandas as pd
from src.pipeline import train_models

risk = pd.read_csv("data/supplier_risk_data.csv")
demand = pd.read_csv("data/weekly_demand.csv")
metrics = train_models(risk, demand)
print("Training complete:", metrics)
print("Risk model report saved to models/risk_metrics.txt")
