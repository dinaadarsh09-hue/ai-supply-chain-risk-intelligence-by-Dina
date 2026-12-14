from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

CAT = ["supplier_tier","region","product_category"]
NUM = ["lead_time_days","defect_rate_pct","inventory_days","demand_volatility_pct",
       "weather_risk_index","geopolitical_risk_index","financial_health_score","on_time_delivery_pct"]
FEATURES = CAT + NUM

def train_models(risk_df, demand_df):
    X = risk_df[FEATURES]
    y = risk_df["risk_level"]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("num", StandardScaler(), NUM)])
    clf = Pipeline([("prep", pre), ("model", RandomForestClassifier(
        n_estimators=250, max_depth=12, class_weight="balanced", random_state=42))])
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    clf.fit(X_train,y_train)
    pred = clf.predict(X_test)
    (MODEL_DIR/"risk_model.joblib").parent.mkdir(exist_ok=True)
    joblib.dump(clf, MODEL_DIR/"risk_model.joblib")
    (MODEL_DIR/"risk_metrics.txt").write_text(
        f"Holdout accuracy: {accuracy_score(y_test,pred):.3f}\n\n{classification_report(y_test,pred)}",
        encoding="utf-8")

    # A supervised regression model using calendar features and lagged demand.
    demand_df = demand_df.copy()
    demand_df["date"] = pd.to_datetime(demand_df["date"])
    demand_df = demand_df.sort_values(["product_category","date"])
    demand_df["week"] = demand_df["date"].dt.isocalendar().week.astype(int)
    demand_df["month"] = demand_df["date"].dt.month
    demand_df["trend"] = demand_df.groupby("product_category").cumcount()
    demand_df["lag_1"] = demand_df.groupby("product_category")["demand_units"].shift(1)
    demand_df["lag_4"] = demand_df.groupby("product_category")["demand_units"].shift(4)
    demand_df["rolling_4"] = demand_df.groupby("product_category")["demand_units"].transform(lambda s:s.shift(1).rolling(4).mean())
    train = demand_df.dropna()
    dcat = ["product_category"]
    dnum = ["week","month","trend","lag_1","lag_4","rolling_4"]
    dpre = ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),dcat),
                              ("num",StandardScaler(),dnum)])
    reg = Pipeline([("prep",dpre),("model",RandomForestRegressor(n_estimators=250,min_samples_leaf=2,random_state=42))])
    reg.fit(train[dcat+dnum],train["demand_units"])
    joblib.dump(reg,MODEL_DIR/"demand_model.joblib")
    return {"risk_accuracy": accuracy_score(y_test,pred), "demand_rows":len(train)}

def predict_supplier_risk(row):
    model = joblib.load(MODEL_DIR/"risk_model.joblib")
    # Model class probability is converted into an interpretable 0-100 score.
    probs = model.predict_proba(row[FEATURES])[0]
    classes = list(model.named_steps["model"].classes_)
    weights = {"Low":20,"Medium":55,"High":85}
    score = sum(probs[i]*weights[classes[i]] for i in range(len(classes)))
    level = "High" if score >= 70 else "Medium" if score >= 42 else "Low"
    return score, level

def forecast_demand(history, horizon=12):
    model = joblib.load(MODEL_DIR/"demand_model.joblib")
    hist = history.copy().sort_values("date")
    hist["date"] = pd.to_datetime(hist["date"])
    cat = hist["product_category"].iloc[0]
    values = hist["demand_units"].astype(float).tolist()
    dates = hist["date"].tolist()
    out=[]
    for step in range(horizon):
        next_date = dates[-1] + pd.Timedelta(weeks=1)
        week = int(next_date.isocalendar().week)
        lag1 = values[-1]
        lag4 = values[-4] if len(values)>=4 else values[-1]
        rolling = float(np.mean(values[-4:]))
        trend = len(values)
        features = pd.DataFrame([{"product_category":cat,"week":week,"month":next_date.month,
                                  "trend":trend,"lag_1":lag1,"lag_4":lag4,"rolling_4":rolling}])
        value = max(0,float(model.predict(features)[0]))
        dates.append(next_date); values.append(value)
        out.append({"date":next_date,"product_category":cat,"demand_units":round(value,1)})
    return pd.DataFrame(out)
