"""
STEP 2 - Clean the data, calculate the ceramic properties, and explore them (EDA).

Reads:   data/brick_tests.csv, data/plants.csv
Writes:  data/brick_dataset_clean.csv   the cleaned table with every calculated property
         reports/cleaning_log.csv       every row that was fixed or removed, and why
         reports/eda_tables.xlsx        summary tables (open in Excel / Google Sheets)
         reports/EDA_REPORT.md          a written summary with the key numbers
         figures/*.png                  16 charts

Run it with:   python src/eda.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # draw charts to files, no window needed
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf

from metrics import (add_ceramic_metrics, add_chemistry_metrics, add_standard_checks, weibull_modulus,
                     EFF_ORDER, SOLID_FIRED, IS_CLASS_TYPES)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, REP = ROOT / "data", ROOT / "figures", ROOT / "reports"
FIG.mkdir(exist_ok=True); REP.mkdir(exist_ok=True)

# ---------- chart style ----------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "axes.prop_cycle": plt.cycler(color=PALETTE), "legend.frameon": False})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("  saved figures/" + name + ".png")


# ===========================================================================
# 1. LOAD
# ===========================================================================
tests = pd.read_csv(DATA / "brick_tests.csv")
plants = pd.read_csv(DATA / "plants.csv")
print(f"Loaded {len(tests)} test lots from {tests['Plant_ID'].nunique()} plants")

# ===========================================================================
# 2. CLEAN - find typing mistakes the way a careful engineer would
# ===========================================================================
log = []
df = tests.copy()

# (a) dry mass written in kg instead of g: a brick weighs 1-5 kg, so a value under 50 "g" is really kg
bad = df["Dry_Mass_g"] < 50
for i in df.index[bad]:
    log.append([df.at[i, "Lot_ID"], "Dry_Mass_g", df.at[i, "Dry_Mass_g"], "Fixed: value in kg, multiplied by 1000"])
df.loc[bad, "Dry_Mass_g"] = df.loc[bad, "Dry_Mass_g"] * 1000

# (b) length written in cm instead of mm: a brick is never shorter than 100 mm
bad = df["Length_mm"] < 100
for i in df.index[bad]:
    log.append([df.at[i, "Lot_ID"], "Length_mm", df.at[i, "Length_mm"], "Fixed: value in cm, multiplied by 10"])
df.loc[bad, "Length_mm"] = df.loc[bad, "Length_mm"] * 10

# (c) impossible masses: the soaked brick must weigh more than the dry brick
bad = (df["Mass_24h_Soak_g"] <= df["Dry_Mass_g"]) | (df["Mass_5h_Boil_g"] < df["Mass_24h_Soak_g"] * 0.99)
for i in df.index[bad]:
    log.append([df.at[i, "Lot_ID"], "masses", "", "Removed: soaked mass lower than dry mass"])
df = df[~bad]

# calculate every property from the raw readings
df = add_ceramic_metrics(df)

# (d) extra zero typed in the failure load: strength far above the rest of the same plant
plant_med = df.groupby("Plant_ID")["Compressive_Strength_MPa"].transform("median")
bad = df["Compressive_Strength_MPa"] > 3 * plant_med
for i in df.index[bad]:
    log.append([df.at[i, "Lot_ID"], "Failure_Load_kN", df.at[i, "Failure_Load_kN"],
                "Removed strength: more than 3x the plant's median (likely an extra zero)"])
df.loc[bad, ["Failure_Load_kN", "Compressive_Strength_MPa", "Specific_Strength_kNm_per_kg"]] = np.nan

log = pd.DataFrame(log, columns=["Lot_ID", "Column", "Original_value", "Action"])
log.to_csv(REP / "cleaning_log.csv", index=False)
print(f"Cleaning: {len(log)} problems found and handled (see reports/cleaning_log.csv)")

# join the clay analysis of each plant, then add chemistry ratios and standard checks
chem_cols = [c for c in plants.columns if c not in ("Brick_Type", "Kiln_or_Curing")]
df = df.merge(plants[chem_cols], on="Plant_ID", how="left")
df = add_chemistry_metrics(df)
df = add_standard_checks(df)
df["Family"] = df["Brick_Type"].map(lambda t: "Fired" if t.startswith(("Burnt", "Heavy")) else
                                    "Refractory" if "refractory" in t else
                                    "Hydraulic" if t in ("Solid concrete block", "Compressed stabilised earth block") else "Chemical")
df.to_csv(DATA / "brick_dataset_clean.csv", index=False)
print(f"Saved data/brick_dataset_clean.csv ({len(df)} rows, {df.shape[1]} columns)")

fired = df[df["Brick_Type"].isin(SOLID_FIRED)].copy()             # solid fired building bricks

# ===========================================================================
# 3. TABLES
# ===========================================================================
key = {"Compressive_Strength_MPa": "Strength (MPa)", "Water_Absorption_24h_pct": "Absorption 24 h (%)",
       "Bulk_Density_kg_m3": "Bulk density (kg/m3)", "Apparent_Porosity_pct": "Apparent porosity (%)",
       "Thermal_Conductivity_W_mK": "Thermal conductivity (W/m.K)"}
summary = df.groupby("Brick_Type").agg(
    Lots=("Lot_ID", "count"), Plants=("Plant_ID", "nunique"),
    **{f"{v} mean": (k, "mean") for k, v in key.items()},
    **{"Strength (MPa) min": ("Compressive_Strength_MPa", "min"), "Strength (MPa) max": ("Compressive_Strength_MPa", "max")},
).round(2).sort_values("Strength (MPa) mean", ascending=False)

def cv(x):
    return x.std() / x.mean() * 100
ceramic = df.groupby("Brick_Type").agg(
    Apparent_porosity_pct=("Apparent_Porosity_pct", "mean"),
    Bulk_density_kg_m3=("Bulk_Density_kg_m3", "mean"),
    Apparent_specific_gravity=("Apparent_Specific_Gravity", "mean"),
    Saturation_coefficient=("Saturation_Coefficient", "mean"),
    Boiling_absorption_pct=("Boiling_Absorption_5h_pct", "mean"),
    Firing_shrinkage_pct=("Firing_Shrinkage_pct", "mean"),
    Specific_strength=("Specific_Strength_kNm_per_kg", "mean"),
    Strength_CV_pct=("Compressive_Strength_MPa", cv),
    Weibull_modulus=("Compressive_Strength_MPa", weibull_modulus),
    Unit_mass_kg=("Unit_Mass_kg", "mean"),
).round(3)

ist = df[df["Brick_Type"].isin(IS_CLASS_TYPES)]
compliance = ist.groupby("Brick_Type").agg(
    Lots=("Lot_ID", "count"),
    Absorption_pass_pct=("IS_Absorption_OK", lambda s: s.mean() * 100),
    Efflorescence_pass_pct=("IS_Efflorescence_OK", lambda s: s.mean() * 100),
    All_checks_pass_pct=("IS_All_Checks_OK", lambda s: s.mean() * 100),
    Median_IS_class=("IS_Class", "median")).round(1)
class_dist = pd.crosstab(ist["Brick_Type"], ist["IS_Class"], normalize="index").mul(100).round(1)
astm = pd.crosstab(fired["Brick_Type"], fired["ASTM_C62_Grade"], normalize="index").mul(100).round(1)
plant_cv = df.groupby(["Brick_Type", "Plant_ID"]).agg(Lots=("Lot_ID", "count"),
                                                      Mean_strength=("Compressive_Strength_MPa", "mean"),
                                                      Strength_CV_pct=("Compressive_Strength_MPa", cv)).round(1)
clay = plants[plants["Clay_Source"] != "None (no clay)"].pipe(add_chemistry_metrics).groupby("Clay_Source")[
    ["SiO2_pct", "Al2O3_pct", "Fe2O3_pct", "CaO_pct", "MgO_pct", "Na2O_K2O_pct", "LOI_pct", "Plasticity_Index",
     "Flux_Index", "Silica_Alumina_Ratio"]].mean().round(2)
fired["T_band"] = pd.cut(fired["Firing_Temp_C"], [800, 900, 950, 1000, 1050, 1100, 1200])
firing = fired.groupby("T_band", observed=True).agg(Lots=("Lot_ID", "count"),
                                                    Porosity_pct=("Apparent_Porosity_pct", "mean"),
                                                    Absorption_pct=("Water_Absorption_24h_pct", "mean"),
                                                    Strength_MPa=("Compressive_Strength_MPa", "mean"),
                                                    Shrinkage_pct=("Firing_Shrinkage_pct", "mean")).round(2)
corr_cols = ["SiO2_pct", "Al2O3_pct", "Fe2O3_pct", "CaO_pct", "Flux_Index", "Firing_Temp_C", "Firing_Shrinkage_pct",
             "Apparent_Porosity_pct", "Bulk_Density_kg_m3", "Water_Absorption_24h_pct", "Saturation_Coefficient",
             "Compressive_Strength_MPa"]
corr = fired[corr_cols].corr().round(2)

# ===========================================================================
# 4. STATISTICAL TESTS
# ===========================================================================
s = fired.dropna(subset=["Apparent_Porosity_pct", "Compressive_Strength_MPa"]).copy()
s["P"] = s["Apparent_Porosity_pct"] / 100
s["lnCS"] = np.log(s["Compressive_Strength_MPa"])
rysh = smf.ols("lnCS ~ P", data=s).fit()
sigma0, b = np.exp(rysh.params["Intercept"]), -rysh.params["P"]
por = smf.ols("Apparent_Porosity_pct ~ Firing_Temp_C + Flux_Index", data=fired).fit()
hand = df.loc[df["Brick_Type"] == "Burnt clay - hand-moulded", "Length_Deviation_mm"]
extr = df.loc[df["Brick_Type"] == "Burnt clay - machine extruded", "Length_Deviation_mm"]
lev = stats.levene(hand.dropna(), extr.dropna())
e = fired.copy()
e["Bad_eff"] = e["Efflorescence"].isin(["Moderate", "Heavy", "Serious"])
e["High_CaMg"] = e["CaO_plus_MgO_pct"] > 6
tab = pd.crosstab(e["High_CaMg"], e["Bad_eff"])
chi2, p_chi, _, _ = stats.chi2_contingency(tab)
bad_hi, bad_lo = e[e["High_CaMg"]]["Bad_eff"].mean() * 100, e[~e["High_CaMg"]]["Bad_eff"].mean() * 100
kw = stats.kruskal(*[g["Compressive_Strength_MPa"].dropna() for _, g in df.groupby("Brick_Type")])
tests_tbl = pd.DataFrame([
    ["Porosity predicts strength (Ryshkewitch)", "OLS of ln(strength) on porosity, solid fired", f"R2 = {rysh.rsquared:.3f}; sigma0 = {sigma0:.1f} MPa; b = {b:.2f}; n = {len(s)}"],
    ["Firing temperature and flux set porosity", "OLS porosity ~ temperature + flux index", f"R2 = {por.rsquared:.3f}; +100 C -> {100 * por.params['Firing_Temp_C']:.1f} points; +1 flux -> {por.params['Flux_Index']:.2f} points"],
    ["Strength differs between types", "Kruskal-Wallis test", f"H = {kw.statistic:.0f}, p = {kw.pvalue:.1e}"],
    ["Hand-moulded less consistent in size", "Levene test on length deviation", f"SD {hand.std():.2f} vs {extr.std():.2f} mm; p = {lev.pvalue:.1e}"],
    ["CaO + MgO > 6% raises efflorescence", "Chi-square test", f"{bad_hi:.0f}% vs {bad_lo:.0f}% moderate or worse; p = {p_chi:.1e}"],
], columns=["Question", "Method", "Result"])

with pd.ExcelWriter(REP / "eda_tables.xlsx") as xw:
    summary.to_excel(xw, sheet_name="Summary_by_type")
    ceramic.to_excel(xw, sheet_name="Ceramic_metrics")
    compliance.to_excel(xw, sheet_name="IS_compliance")
    class_dist.to_excel(xw, sheet_name="IS_class_distribution")
    astm.to_excel(xw, sheet_name="ASTM_grades")
    plant_cv.to_excel(xw, sheet_name="Plant_consistency")
    clay.to_excel(xw, sheet_name="Clay_sources")
    firing.to_excel(xw, sheet_name="Firing_effect")
    corr.to_excel(xw, sheet_name="Correlations_fired")
    tests_tbl.to_excel(xw, sheet_name="Statistical_tests", index=False)
print("Saved reports/eda_tables.xlsx")

# ===========================================================================
# 5. FIGURES
# ===========================================================================
order = df.groupby("Brick_Type")["Compressive_Strength_MPa"].median().sort_values().index

def box(col, label, name, title, log=False):
    o = df.groupby("Brick_Type")[col].median().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.boxplot(data=df, y="Brick_Type", x=col, order=o, color="#9dc8f7", linecolor="#1757ac",
                linewidth=1, fliersize=2, width=0.6, ax=ax, log_scale=log)
    if log:
        ax.set_xticks([2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["2", "5", "10", "20", "50", "100"]); ax.minorticks_off()
    ax.set_xlabel(label); ax.set_ylabel(""); ax.set_title(title); ax.grid(axis="y", visible=False)
    save(fig, name)

c = df["Brick_Type"].value_counts().sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(c.index, c.values, color=PALETTE[0], height=0.6)
ax.set_xlabel("Tested lots"); ax.set_title(f"{len(df)} tested lots from {df['Plant_ID'].nunique()} plants"); ax.grid(axis="y", visible=False)
save(fig, "01_lots_per_type")
box("Compressive_Strength_MPa", "Compressive strength (MPa, log scale)", "02_strength_by_type", "Compressive strength by brick type", log=True)
box("Water_Absorption_24h_pct", "24 h water absorption (%)", "03_absorption_by_type", "Water absorption by brick type")
box("Bulk_Density_kg_m3", "Bulk density (kg/m3)", "04_density_by_type", "Bulk density by brick type")

DIV = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#c2410c", "#f47230", "#f2f2f2", "#257de0", "#0e3d7e"])
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(9, 7.5))
short = [x.replace("_pct", "").replace("_MPa", "").replace("_kg_m3", "").replace("_24h", "").replace("_", " ") for x in corr_cols]
sns.heatmap(corr, cmap=DIV, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7.5}, xticklabels=short,
            yticklabels=short, linewidths=1, linecolor="white", ax=ax, cbar_kws={"label": "Pearson r"})
ax.set_title("Correlations among fired-brick variables")
save(fig, "05_correlation_heatmap")

fig, ax = plt.subplots(figsize=(8, 5.2))
for i, t in enumerate(sorted(s["Brick_Type"].unique())):
    d = s[s["Brick_Type"] == t]
    ax.scatter(d["Apparent_Porosity_pct"], d["Compressive_Strength_MPa"], s=16, color=PALETTE[i], edgecolor="white", lw=0.4, label=t)
Pg = np.linspace(s["P"].min(), s["P"].max(), 200)
ax.plot(Pg * 100, sigma0 * np.exp(-b * Pg), color=INK, lw=2, label=f"Ryshkewitch fit, R2 = {rysh.rsquared:.2f}")
ax.set_xlabel("Apparent porosity (%)"); ax.set_ylabel("Compressive strength (MPa)")
ax.set_title("Strength falls exponentially as porosity rises"); ax.legend(fontsize=8)
save(fig, "06_porosity_vs_strength")

fig, ax = plt.subplots(figsize=(8, 5))
sc = ax.scatter(fired["Firing_Temp_C"], fired["Apparent_Porosity_pct"], c=fired["Flux_Index"], cmap=SEQ, s=18, edgecolor="#999", lw=0.3)
fig.colorbar(sc, ax=ax, label="Flux index of the clay (wt%)")
ax.set_xlabel("Firing temperature (C)"); ax.set_ylabel("Apparent porosity (%)")
ax.set_title("Hotter firing and fluxier clay both close the pores")
save(fig, "07_firing_vs_porosity")

fig, ax = plt.subplots(figsize=(10, 3.6))
sns.heatmap(class_dist, cmap=SEQ, annot=True, fmt=".0f", linewidths=1, linecolor="white", ax=ax,
            cbar_kws={"label": "% of lots"})
ax.set_xlabel("IS 1077 class (N/mm2; 0 = below 3.5)"); ax.set_ylabel(""); ax.set_title("IS strength class reached, by brick type")
save(fig, "08_is_class_distribution")

cp = compliance.sort_values("All_checks_pass_pct")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(cp.index, cp["All_checks_pass_pct"], color=PALETTE[0], height=0.55)
for i, v in enumerate(cp["All_checks_pass_pct"]):
    ax.text(v + 1, i, f"{v:.0f}%", va="center", color=INK2, fontsize=9)
ax.set_xlim(0, 105); ax.set_xlabel("Lots passing all IS checks (%)"); ax.set_title("IS compliance by brick type"); ax.grid(axis="y", visible=False)
save(fig, "09_is_pass_rates")

fig, ax = plt.subplots(figsize=(7, 4.8))
for i, t in enumerate(["Burnt clay - hand-moulded", "Burnt clay - machine extruded"]):
    st = np.sort(df.loc[df["Brick_Type"] == t, "Compressive_Strength_MPa"].dropna().values)
    F = (np.arange(1, len(st) + 1) - 0.5) / len(st)
    ax.scatter(np.log(st), np.log(np.log(1 / (1 - F))), s=12, color=PALETTE[i], label=f"{t} (m = {weibull_modulus(st):.1f})")
ax.set_xlabel("ln(strength)"); ax.set_ylabel("ln ln(1 / (1 - F))")
ax.set_title("Weibull plot: a steeper line means more reliable strength"); ax.legend(fontsize=8.5)
save(fig, "10_weibull_plot")

fig, ax = plt.subplots(figsize=(7.5, 4.5))
e["Eff_rank"] = e["Efflorescence"].map({x: i for i, x in enumerate(EFF_ORDER)})
sns.stripplot(data=e, x="CaO_plus_MgO_pct", y="Efflorescence", order=EFF_ORDER, color=PALETTE[1], size=3, jitter=0.25, ax=ax)
ax.axvline(6, color=INK2, ls="--", lw=1)
ax.set_xlabel("CaO + MgO in the clay (wt%)"); ax.set_ylabel("")
ax.set_title("Lime and magnesia-rich clays show worse efflorescence")
save(fig, "11_efflorescence_vs_lime")

fig, ax = plt.subplots(figsize=(8, 5))
pc = plant_cv.reset_index()
o = pc.groupby("Brick_Type")["Strength_CV_pct"].median().sort_values().index
sns.stripplot(data=pc, y="Brick_Type", x="Strength_CV_pct", order=o, color=PALETTE[0], size=6, ax=ax)
ax.set_xlabel("Strength variation within a plant, CV (%)"); ax.set_ylabel(""); ax.set_title("Quality consistency: each dot is one plant")
ax.grid(axis="y", visible=False)
save(fig, "12_plant_consistency")

box("Length_Deviation_mm", "Length minus nominal size (mm)", "13_dimension_deviation", "Dimensional accuracy by brick type")

t = df.dropna(subset=["Thermal_Conductivity_W_mK"])
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for i, f in enumerate(["Fired", "Refractory", "Chemical", "Hydraulic"]):
    d = t[t["Family"] == f]
    ax.scatter(d["Gross_Density_kg_m3"], d["Thermal_Conductivity_W_mK"], s=18, color=PALETTE[i], edgecolor="white", lw=0.4, label=f)
ax.set_xlabel("Density (kg/m3)"); ax.set_ylabel("Thermal conductivity (W/m.K)")
ax.set_title("Lighter bricks insulate better"); ax.legend()
save(fig, "14_conductivity_vs_density")

fig, ax = plt.subplots(figsize=(8, 4.5))
clay[["SiO2_pct", "Al2O3_pct", "Fe2O3_pct", "CaO_pct", "Na2O_K2O_pct", "LOI_pct"]].plot.bar(ax=ax, width=0.8, color=PALETTE[:6])
ax.set_ylabel("wt%"); ax.set_xlabel(""); ax.set_title("Average clay chemistry by raw-material source")
ax.tick_params(axis="x", rotation=15); ax.legend(fontsize=8, ncol=3)
save(fig, "15_clay_chemistry")

fig, ax = plt.subplots(figsize=(8, 4.5))
fb = firing.reset_index()
ax.plot(fb["T_band"].astype(str), fb["Strength_MPa"], marker="o", color=PALETTE[0], label="Strength (MPa)")
ax.plot(fb["T_band"].astype(str), fb["Absorption_pct"], marker="s", color=PALETTE[1], label="Absorption (%)")
ax.set_xlabel("Firing temperature band (C)"); ax.set_title("Firing hotter raises strength and lowers absorption"); ax.legend()
save(fig, "16_firing_bands")

# ===========================================================================
# 6. WRITTEN REPORT
# ===========================================================================
best_cons = ceramic["Weibull_modulus"].idxmax()
lines = [
    "# EDA report - BrickAdvisor sample dataset", "",
    "> The data is SYNTHETIC (made by src/generate_data.py). Numbers show the method, not facts about real bricks.", "",
    f"* Dataset: **{len(df)} tested lots** from **{df['Plant_ID'].nunique()} plants**, 12 brick types.",
    f"* Cleaning: **{len(log)} problems** found in the raw register (unit mistakes, impossible masses, extra zeros); see `reports/cleaning_log.csv`.",
    "", "## Key findings", "",
    f"1. **Strength by type:** mean strength runs from {summary['Strength (MPa) mean'].min():.1f} MPa ({summary['Strength (MPa) mean'].idxmin()}) "
    f"to {summary['Strength (MPa) mean'].max():.1f} MPa ({summary['Strength (MPa) mean'].idxmax()}). The types differ significantly (Kruskal-Wallis p = {kw.pvalue:.1e}).",
    f"2. **Porosity controls strength:** for solid fired bricks, ln(strength) = ln({sigma0:.1f}) - {b:.2f} x porosity (R2 = {rysh.rsquared:.2f}).",
    f"3. **Firing closes pores:** every +100 C lowers apparent porosity by {abs(100 * por.params['Firing_Temp_C']):.1f} points, and every +1 wt% of flux index by {abs(por.params['Flux_Index']):.2f} points (R2 = {por.rsquared:.2f}).",
    f"4. **Efflorescence:** {bad_hi:.0f}% of fired lots from clays with CaO + MgO above 6% show moderate or worse efflorescence, against {bad_lo:.0f}% of the rest (p = {p_chi:.1e}).",
    f"5. **Size accuracy:** hand-moulded bricks vary {hand.std():.1f} mm in length against {extr.std():.1f} mm for extruded (Levene p = {lev.pvalue:.1e}).",
    f"6. **Reliability (Weibull modulus):** the most consistent type is {best_cons} (m = {ceramic['Weibull_modulus'].max():.1f}); hand-moulded clay has m = {ceramic.loc['Burnt clay - hand-moulded', 'Weibull_modulus']:.1f}.",
    "", "## IS 1077 compliance (all checks)", "",
] + [f"* {t}: {r['All_checks_pass_pct']:.0f}% of lots pass" for t, r in compliance.iterrows()] + [
    "", "## Ceramic properties by type", "", ceramic.round(2).to_markdown(), "",
    "## Figures", "", "All charts are in the `figures/` folder (01 to 16).",
]
(REP / "EDA_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
print("Saved reports/EDA_REPORT.md")
print("\nEDA finished.")
