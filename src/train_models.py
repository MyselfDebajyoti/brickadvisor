"""
STEP 3 - Train the models the website uses, test them honestly, and save them.

Reads:   data/brick_dataset_clean.csv   (made by eda.py)
Writes:  models/maker_strength.joblib       predicts compressive strength from clay + firing
         models/maker_absorption.joblib     predicts 24 h water absorption from clay + firing
         models/maker_efflorescence.joblib  predicts the chance of moderate-or-worse efflorescence
         models/quick_class.joblib          predicts the strength band from cheap site measurements
         models/model_card.json             accuracy, error ranges, the data range each model has seen,
                                            and whether each model passed the quality gate
         figures/17_model_check.png, figures/18_what_drives_strength.png

How the testing works (important for your report):
  Models are tested with GroupKFold by PLANT. The model is always tested on plants it never saw
  while training, which is how it will be used on a new kiln. This stops it from looking better
  than it really is.

Run it with:   python src/train_models.py
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, roc_auc_score

from metrics import SOLID_FIRED, IS_CLASS_TYPES, EFF_ORDER

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA, MOD, FIG = ROOT / "data", ROOT / "models", ROOT / "figures"
MOD.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

# Quality gate: a model is used by the website only if it meets these targets on unseen plants.
GATE = {"strength_MAPE_pct": 25.0, "absorption_MAE_pct": 2.5, "efflorescence_AUC": 0.75, "quick_class_accuracy": 0.70}

df = pd.read_csv(DATA / "brick_dataset_clean.csv")
card = {"data_note": "Trained on SYNTHETIC sample data. Retrain on real lab and literature data before giving real advice.",
        "gate_targets": GATE, "models": {}}
gkf = GroupKFold(n_splits=5)

# ===========================================================================
# MAKER MODELS: clay chemistry + firing -> strength, absorption, efflorescence
# ===========================================================================
fired = df[df["Brick_Type"].isin(SOLID_FIRED)].copy()
fired["Hand_Moulded"] = (fired["Brick_Type"] == "Burnt clay - hand-moulded").astype(int)
fired["Fly_Ash_pct"] = fired["Fly_Ash_pct"].fillna(0)
MAKER_FEATURES = ["Hand_Moulded", "SiO2_pct", "Al2O3_pct", "Fe2O3_pct", "CaO_pct", "MgO_pct", "Na2O_K2O_pct",
                  "SO3_pct", "LOI_pct", "Flux_Index", "Fly_Ash_pct", "Firing_Temp_C", "Soak_h"]
fired = fired.dropna(subset=MAKER_FEATURES)


def train_regressor(target, log_target, name):
    d = fired.dropna(subset=[target])
    X, y, g = d[MAKER_FEATURES], d[target].values, d["Plant_ID"]
    yt = np.log(y) if log_target else y
    candidates = {
        "Ridge regression (simple baseline)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                                       subsample=0.8, random_state=0),
    }
    results = {}
    for label, model in candidates.items():
        pred = cross_val_predict(model, X, yt, cv=gkf, groups=g)
        p = np.exp(pred) if log_target else pred
        results[label] = dict(pred=p, oof=pred, MAE=mean_absolute_error(y, p), R2=r2_score(y, p),
                              MAPE=float(np.mean(np.abs(p - y) / y) * 100))
        print(f"  {name:<14} {label:<36} MAE = {results[label]['MAE']:.2f}   error = {results[label]['MAPE']:.1f}%   R2 = {results[label]['R2']:.3f}")
    best = min(results, key=lambda k: results[k]["MAE"])
    resid = yt - results[best]["oof"]                      # out-of-fold errors on unseen plants
    lo, hi = np.percentile(resid, [10, 90])                # 80% of real values fall in this band
    final = candidates[best].fit(X, yt)
    joblib.dump(final, MOD / f"maker_{name}.joblib")
    ranges = {f: [float(X[f].min()), float(X[f].max())] for f in MAKER_FEATURES}   # what the model has seen
    return dict(model=best, log_target=log_target, MAE=round(results[best]["MAE"], 3), R2=round(results[best]["R2"], 3),
                MAPE_pct=round(results[best]["MAPE"], 1),
                interval_low=float(lo), interval_high=float(hi), n_train=int(len(d)), n_plants=int(g.nunique()),
                all_candidates={k: {"MAE": round(v["MAE"], 3), "R2": round(v["R2"], 3)} for k, v in results.items()},
                feature_range=ranges, features=MAKER_FEATURES), results[best]["pred"], y, final

print("Training maker models (tested on unseen plants):")
card["models"]["strength"], pred_cs, true_cs, m_cs = train_regressor("Compressive_Strength_MPa", True, "strength")
card["models"]["absorption"], pred_wa, true_wa, _ = train_regressor("Water_Absorption_24h_pct", False, "absorption")
card["models"]["strength"]["gate_passed"] = card["models"]["strength"]["MAPE_pct"] <= GATE["strength_MAPE_pct"]
card["models"]["absorption"]["gate_passed"] = card["models"]["absorption"]["MAE"] <= GATE["absorption_MAE_pct"]

# efflorescence risk
e = fired.dropna(subset=["Efflorescence"])
ye = e["Efflorescence"].isin(["Moderate", "Heavy", "Serious"]).astype(int)
clf = GradientBoostingClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=0)
proba = cross_val_predict(clf, e[MAKER_FEATURES], ye, cv=gkf, groups=e["Plant_ID"], method="predict_proba")[:, 1]
auc, acc = roc_auc_score(ye, proba), accuracy_score(ye, proba > 0.5)
print(f"  efflorescence  Gradient boosting classifier          AUC = {auc:.3f}   accuracy = {acc:.3f}")
joblib.dump(clf.fit(e[MAKER_FEATURES], ye), MOD / "maker_efflorescence.joblib")
card["models"]["efflorescence"] = dict(model="Gradient boosting classifier", AUC=round(auc, 3), accuracy=round(acc, 3),
                                       n_train=int(len(e)), gate_passed=bool(auc >= GATE["efflorescence_AUC"]),
                                       features=MAKER_FEATURES)

# ===========================================================================
# QUICK CHECK: cheap site measurements -> strength band (no crushing machine)
# ===========================================================================
q = df[df["Brick_Type"].isin(IS_CLASS_TYPES)].dropna(subset=["IS_Class", "Water_Absorption_24h_pct"]).copy()
q["Envelope_Density_kg_m3"] = q["Dry_Mass_g"] / (q["Length_mm"] * q["Width_mm"] * q["Height_mm"]) * 1e6
q["Efflorescence_rank"] = q["Efflorescence"].map({x: i for i, x in enumerate(EFF_ORDER)})
q["Band"] = pd.cut(q["IS_Class"], [-1, 7.4, 12.5, 100], labels=["Low (below 7.5)", "Medium (7.5-12.5)", "High (15 and above)"]).astype(str)
QUICK_NUM = ["Envelope_Density_kg_m3", "Water_Absorption_24h_pct", "Length_Deviation_mm", "Warpage_mm", "Efflorescence_rank"]
QUICK_CAT = ["Brick_Type"]
pre = make_column_transformer((SimpleImputer(strategy="median"), QUICK_NUM),
                              (OneHotEncoder(handle_unknown="ignore"), QUICK_CAT))
quick = make_pipeline(pre, RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced", random_state=0))
pq = cross_val_predict(quick, q[QUICK_NUM + QUICK_CAT], q["Band"], cv=gkf, groups=q["Plant_ID"])
qacc = accuracy_score(q["Band"], pq)
print(f"  quick check    Random forest (strength band)          accuracy = {qacc:.3f}")
joblib.dump(quick.fit(q[QUICK_NUM + QUICK_CAT], q["Band"]), MOD / "quick_class.joblib")
card["models"]["quick_class"] = dict(model="Random forest classifier", accuracy=round(qacc, 3), n_train=int(len(q)),
                                     gate_passed=bool(qacc >= GATE["quick_class_accuracy"]), features=QUICK_NUM + QUICK_CAT,
                                     feature_range={f: [float(q[f].quantile(0.01)), float(q[f].quantile(0.99))] for f in QUICK_NUM})

# ===========================================================================
# Presets for the website: average clay of each source in the data
# ===========================================================================
plants = pd.read_csv(DATA / "plants.csv")
presets = plants[plants["Plant_ID"].isin(fired["Plant_ID"].unique())]      # only clays the maker models were trained on
card["clay_presets"] = presets.groupby("Clay_Source")[["SiO2_pct", "Al2O3_pct", "Fe2O3_pct", "CaO_pct", "MgO_pct",
                                                       "Na2O_K2O_pct", "SO3_pct", "LOI_pct"]].mean().round(2).to_dict(orient="index")
# firing temperatures seen for each product, so the website never predicts outside them
fired["Product"] = np.where(fired["Brick_Type"] == "Burnt clay - hand-moulded", "Hand-moulded clay brick",
                   np.where(fired["Brick_Type"] == "Burnt clay fly ash", "Burnt clay fly ash brick", "Machine-extruded clay brick"))
card["firing_range_by_product"] = {p: [int(g["Firing_Temp_C"].min()), int(g["Firing_Temp_C"].max())]
                                   for p, g in fired.groupby("Product")}
(MOD / "model_card.json").write_text(json.dumps(card, indent=2))
print("Saved models/ (4 models + model_card.json)")

# ===========================================================================
# Charts for the report
# ===========================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (t, p, lab, low) in zip(axes, [(true_cs, pred_cs, "Compressive strength (MPa)", "compressive strength (MPa)"),
                                       (true_wa, pred_wa, "Water absorption (%)", "water absorption (%)")]):
    ax.scatter(t, p, s=12, color="#257de0", alpha=0.7, edgecolor="white", lw=0.3)
    lim = [min(t.min(), p.min()), max(t.max(), p.max())]
    ax.plot(lim, lim, color="#666666", ls="--", lw=1)
    ax.set_xlabel(f"Measured {low}"); ax.set_ylabel(f"Predicted {low}")
    ax.set_title(f"{lab}: tested on unseen plants", fontsize=11, loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "17_model_check.png", dpi=160, bbox_inches="tight"); plt.close(fig)

if hasattr(m_cs, "feature_importances_"):
    imp = pd.Series(m_cs.feature_importances_, index=MAKER_FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([c.replace("_pct", "").replace("_", " ") for c in imp.index], imp.values, color="#257de0", height=0.6)
    ax.set_xlabel("Share of the model's decisions"); ax.set_title("What drives strength in the model", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIG / "18_what_drives_strength.png", dpi=160, bbox_inches="tight"); plt.close(fig)
print("Saved figures/17_model_check.png and figures/18_what_drives_strength.png")
print("\nQuality gate:", {k: v.get("gate_passed") for k, v in card["models"].items()})
