"""predict.py: load the saved model, fill blanks, give a risk tier and the top reasons."""
import joblib
import numpy as np
import pandas as pd
import shap

from features import add_features   # noqa: F401  (the saved model needs this function to load)

MODEL_PATH = "return_abuse_model.joblib"
TIERS = ["Auto-Approve", "Soft Verification", "Manual Investigation"]

_cache = {}


def load_model(path=MODEL_PATH):
    """Load the model once and keep it in memory."""
    if "art" not in _cache:
        art = joblib.load(path)
        rf = art["pipeline"].named_steps["model"]
        _cache["art"] = art
        _cache["explainer"] = shap.TreeExplainer(rf)
    return _cache["art"], _cache["explainer"]


def fill_rules(df):
    """Rule-based fills that use other columns of the same row (no guessing)."""
    df = df.copy()
    if {"order_date", "return_date"} <= set(df.columns):
        gap = (pd.to_datetime(df["return_date"], errors="coerce")
               - pd.to_datetime(df["order_date"], errors="coerce")).dt.days
        df["days_to_return"] = df["days_to_return"].fillna(gap)
    value = pd.to_numeric(df["avg_order_value_usd"], errors="coerce")
    df["is_high_value_item"] = df["is_high_value_item"].fillna((value > 200).astype(float).where(value.notnull()))
    return df


def assign_tier(proba, auto_cut, fraud_cut):
    return np.select(
        [proba[:, 2] >= fraud_cut, proba[:, 0] >= auto_cut],
        ["Manual Investigation", "Auto-Approve"],
        default="Soft Verification")


def top_reasons(df_rows, pred_class, top_k=3):
    """For each row, the top_k features that pushed the model towards its answer."""
    art, explainer = load_model()
    pipe, names, classes = art["pipeline"], art["feature_names"], art["class_names"]

    X_t = pipe[:-1].transform(df_rows)
    X_t = X_t.toarray() if hasattr(X_t, "toarray") else np.asarray(X_t)
    sv = explainer.shap_values(X_t)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv          # (rows, features, classes)
    real = pipe.named_steps["features"].transform(df_rows).reset_index(drop=True)

    texts = []
    for i, cls in enumerate(pred_class):
        contrib = pd.Series(sv[i, :, cls], index=names)
        parts = []
        for name in contrib.abs().sort_values(ascending=False).head(top_k).index:
            value = real.loc[i, name] if name in real.columns else "yes"
            if isinstance(value, (float, np.floating)):
                value = round(float(value), 2)
            way = "raises" if contrib[name] > 0 else "lowers"
            parts.append(f"{name} = {value} ({way} {classes[cls]} by {abs(contrib[name]) * 100:.0f} pts)")
        texts.append("; ".join(parts))
    return texts


def predict_requests(df, reasons="review"):
    """
    df: requests with the required columns (blanks allowed).
    reasons: "review" = reasons only for Soft/Manual rows (fast), "all" = every row, "none" = no reasons.
    """
    art, _ = load_model()
    required = art["required_cols"]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"These columns are missing from your file: {missing}")

    data = fill_rules(df)[required + [c for c in ("order_id",) if c in df.columns]]
    proba = art["pipeline"].predict_proba(data[required])
    classes = np.array(art["class_names"])
    pred_class = proba.argmax(axis=1)

    out = pd.DataFrame(index=df.index)
    if "order_id" in df.columns:
        out["order_id"] = df["order_id"]
    out["predicted"] = classes[pred_class]
    out["confidence"] = proba.max(axis=1).round(3)
    out["tier"] = assign_tier(proba, art["auto_cut"], art["fraud_cut"])
    for k, name in enumerate(classes):
        out[f"p_{name}"] = proba[:, k].round(3)

    out["reasons"] = ""
    if reasons != "none":
        pick = np.ones(len(out), bool) if reasons == "all" else (out["tier"] != "Auto-Approve").to_numpy()
        if pick.any():
            explain = pred_class.copy()
            doubt = (pred_class == 0) & (out["tier"] != "Auto-Approve").to_numpy()
            explain[doubt] = 1 + proba[doubt, 1:].argmax(axis=1)
            out.loc[pick, "reasons"] = top_reasons(data[required].loc[pick], explain[pick])
    return out


if __name__ == "__main__":
    sample = pd.read_csv("sample_requests.csv")
    result = predict_requests(sample)
    pd.set_option("display.width", 220, "display.max_colwidth", 120)
    print(result[["predicted", "confidence", "tier", "reasons"]].head(8))
    print(result["tier"].value_counts())
