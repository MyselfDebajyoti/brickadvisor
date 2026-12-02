"""
BrickAdvisor website (Streamlit).

Run it on your computer with:     streamlit run app/streamlit_app.py
It opens in your browser at http://localhost:8501

Pages
  1. I'm buying bricks   - pick a use, get the right brick types and what to check on delivery
  2. I'm making bricks   - enter a clay and firing, get predicted quality and a firing window
  3. Quick quality check - estimate a delivery's strength band without a crushing machine
  4. Brick library       - how each brick is made, its typical properties, the standards
  5. About and limits    - where the data comes from and how accurate the models are
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metrics import is_class, EFF_ORDER, IS_CLASS_TYPES  # noqa: E402

st.set_page_config(page_title="BrickAdvisor", page_icon="🧱", layout="wide")


# ---------------------------------------------------------------------------
# Load data and models once (cached so the site stays fast)
# ---------------------------------------------------------------------------
def build_if_missing():
    """If the data or models are missing (or were made with other library versions), rebuild them."""
    import subprocess
    need_data = not (ROOT / "data" / "brick_dataset_clean.csv").exists()
    try:
        if not need_data:
            for f in ["maker_strength", "maker_absorption", "maker_efflorescence", "quick_class"]:
                joblib.load(ROOT / "models" / f"{f}.joblib")
            return
    except Exception:
        pass
    with st.spinner("First run: building the dataset and training the models (about 1 minute)..."):
        steps = (["generate_data.py", "eda.py"] if need_data else []) + ["train_models.py"]
        for step in steps:
            subprocess.run([sys.executable, str(ROOT / "src" / step)], check=True, cwd=ROOT)


build_if_missing()


@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "data" / "brick_dataset_clean.csv")
    rules = pd.read_csv(ROOT / "data" / "rules.csv")
    lib = pd.read_csv(ROOT / "data" / "brick_library.csv").set_index("Brick_Type")
    return df, rules, lib


@st.cache_resource
def load_models():
    card = json.loads((ROOT / "models" / "model_card.json").read_text())
    models = {n: joblib.load(ROOT / "models" / f"{f}.joblib") for n, f in
              [("strength", "maker_strength"), ("absorption", "maker_absorption"),
               ("efflorescence", "maker_efflorescence"), ("quick", "quick_class")]}
    return card, models


df, rules, lib = load_data()
card, models = load_models()
EFF_RANK = {e: i for i, e in enumerate(EFF_ORDER)}

st.sidebar.title("🧱 BrickAdvisor")
page = st.sidebar.radio("Go to", ["I'm buying bricks", "I'm making bricks", "Quick quality check",
                                  "Brick library", "About and limits"])
st.sidebar.caption("Guidance only. It does not replace structural design or lab testing.")
st.sidebar.warning("Demo version: models are trained on synthetic sample data.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def lots_meeting(d, min_cs, max_wa, max_eff, need_sw):
    """True for each tested lot that meets every requirement."""
    ok = d["Compressive_Strength_MPa"] >= min_cs
    if not pd.isna(max_wa):
        ok &= d["Water_Absorption_24h_pct"] <= max_wa
    if isinstance(max_eff, str):
        ok &= d["Efflorescence"].map(EFF_RANK) <= EFF_RANK[max_eff]
    if need_sw:
        ok &= d["Saturation_Coefficient"] <= 0.78
    return ok


def type_profile(t):
    d = df[df["Brick_Type"] == t]
    q = lambda c, p: d[c].quantile(p)
    return dict(strength=(q("Compressive_Strength_MPa", .1), q("Compressive_Strength_MPa", .5), q("Compressive_Strength_MPa", .9)),
                absorption=(q("Water_Absorption_24h_pct", .1), q("Water_Absorption_24h_pct", .5), q("Water_Absorption_24h_pct", .9)),
                density=d["Gross_Density_kg_m3"].median(), k=d["Thermal_Conductivity_W_mK"].median(),
                mass=d["Unit_Mass_kg"].median(), lots=len(d), plants=d["Plant_ID"].nunique())


# ===========================================================================
# PAGE 1 - BUYER
# ===========================================================================
if page == "I'm buying bricks":
    st.title("Which brick should I use?")
    st.write("Tell us what you are building. BrickAdvisor filters out bricks that can't do the job, using rules from the "
             "Indian Standards, then ranks the rest using test data.")

    c1, c2, c3 = st.columns(3)
    use_label = c1.selectbox("What are you building?", rules["use_label"])
    exposure = c2.selectbox("Where is it?", ["Dry inland area", "Humid or heavy-rain area", "Coastal (salty air)",
                                             "Freezing winters"])
    priority = c3.selectbox("What matters most?", ["Strength and durability", "Heat insulation", "Light weight",
                                                    "Eco-friendly material"])
    rule = rules[rules["use_label"] == use_label].iloc[0]

    # ----- requirements from the rule + exposure -----
    min_cs, max_wa, max_eff = float(rule["min_strength_MPa"]), rule["max_absorption_pct"], rule["max_efflorescence"]
    need_sw = False
    if exposure in ("Humid or heavy-rain area", "Coastal (salty air)") and rule["allowed_families"] != "Refractory":
        max_wa = 15.0 if pd.isna(max_wa) else min(float(max_wa), 15.0)
        max_eff = "Slight"
    if exposure == "Freezing winters" and rule["allowed_families"] != "Refractory":
        need_sw = True

    with st.container(border=True):
        st.subheader("What your bricks must meet")
        r1, r2, r3 = st.columns(3)
        r1.metric("Minimum compressive strength", f"{min_cs:g} MPa", help="IS 1077 class = this number in N/mm²")
        r2.metric("Maximum 24 h water absorption", "No limit" if pd.isna(max_wa) else f"{float(max_wa):g} %")
        r3.metric("Worst efflorescence allowed", max_eff if isinstance(max_eff, str) else "Not applicable")
        if need_sw:
            st.write("Freezing climate: choose fired bricks of ASTM C62 grade SW (saturation coefficient 0.78 or lower).")
        st.caption(f"Basis: {rule['basis']}. {rule['note']}")
        if rule["ask_storeys"] == "yes":
            st.warning("Load-bearing walls must be designed by a structural engineer to IS 1905. "
                       "The minimum class shown here is a starting point, not a design.")

    # ----- filter and rank -----
    fams = rule["allowed_families"].split(";")
    excluded = [] if pd.isna(rule["excluded_types"]) else rule["excluded_types"].split(";")
    rows = []
    for t, d in df.groupby("Brick_Type"):
        if d["Family"].iloc[0] not in fams or t in excluded:
            continue
        if need_sw and d["Family"].iloc[0] != "Fired":
            continue
        pass_rate = lots_meeting(d.dropna(subset=["Compressive_Strength_MPa"]), min_cs, max_wa, max_eff, need_sw).mean() * 100
        prof = type_profile(t)
        rows.append(dict(Brick_Type=t, pass_rate=pass_rate, strength=prof["strength"][1], absorption=prof["absorption"][1],
                         density=prof["density"], k=prof["k"], eco=lib.loc[t, "Eco_score"]))
    cand = pd.DataFrame(rows)
    suitable = cand[cand["pass_rate"] >= 50].copy()
    if suitable.empty:
        st.error("No brick type in the data meets these requirements reliably. Ask a structural engineer.")
        st.stop()
    key = {"Strength and durability": ("strength", False), "Heat insulation": ("k", True),
           "Light weight": ("density", True), "Eco-friendly material": ("eco", False)}[priority]
    suitable["rank_score"] = suitable[key[0]].rank(ascending=not key[1], pct=True) * 0.6   # key[1] = lower is better + suitable["pass_rate"] / 100 * 0.4
    top = suitable.sort_values("rank_score", ascending=False).head(3)

    st.subheader("Recommended bricks")
    cols = st.columns(len(top))
    for col, (_, r) in zip(cols, top.iterrows()):
        t = r["Brick_Type"]; prof = type_profile(t)
        with col.container(border=True):
            st.markdown(f"### {t}")
            st.caption(f"{lib.loc[t, 'Standard']}")
            st.metric("Tested lots meeting all your requirements", f"{r['pass_rate']:.0f} %")
            st.write(f"**Typical strength:** {prof['strength'][0]:.1f}–{prof['strength'][2]:.1f} MPa")
            st.write(f"**Typical absorption:** {prof['absorption'][0]:.1f}–{prof['absorption'][2]:.1f} %")
            st.write(f"**Density:** {prof['density']:.0f} kg/m³ · **Insulation (k):** {prof['k']:.2f} W/m·K")
            st.write(f"**Good for:** {lib.loc[t, 'Good_for']}")
            st.write(f"**Watch out for:** {lib.loc[t, 'Watch_out_for']}")
            with st.expander("How it is made"):
                st.write(lib.loc[t, "How_it_is_made"])
                st.write(f"**Raw materials:** {lib.loc[t, 'Raw_materials']}")
            if r["pass_rate"] < 80:
                st.info("Not every supplier reaches this. Ask for test certificates and check the delivery.")

    st.subheader("Compare all suitable types")
    show = suitable.sort_values("rank_score", ascending=False)[["Brick_Type", "pass_rate", "strength", "absorption", "density", "k"]]
    show.columns = ["Brick type", "Lots meeting requirements (%)", "Median strength (MPa)", "Median absorption (%)",
                    "Density (kg/m³)", "Thermal conductivity (W/m·K)"]
    st.dataframe(show.round(2), hide_index=True, width="stretch")
    rejected = cand[cand["pass_rate"] < 50]
    if len(rejected):
        st.caption("Not recommended (fewer than half the tested lots meet the requirements): " + ", ".join(rejected["Brick_Type"]))

    with st.container(border=True):
        st.subheader("Delivery checklist (IS 3495)")
        st.markdown(f"""
- Pick **5 bricks at random** from the delivery for each test.
- **Compressive strength** (IS 3495 Part 1): average at least **{min_cs:g} MPa**.
- **Water absorption, 24 h** (IS 3495 Part 2): average at most **{'no limit' if pd.isna(max_wa) else f'{float(max_wa):g} %'}**.
- **Efflorescence** (IS 3495 Part 3): no worse than **{max_eff if isinstance(max_eff, str) else 'n/a'}**.
- **Size**: 20 bricks in a row should measure 3800 ± 80 mm (modular) or 4600 ± 80 mm (230 mm bricks).
- Bricks should ring when struck together and show no cracks, lumps of lime or black cores when broken.""")

# ===========================================================================
# PAGE 2 - MAKER
# ===========================================================================
elif page == "I'm making bricks":
    st.title("What will my clay and firing give me?")
    st.write("Enter your clay analysis and firing plan. BrickAdvisor predicts strength, water absorption and "
             "efflorescence risk, and suggests a firing window for your target class.")
    m_cs, m_wa = card["models"]["strength"], card["models"]["absorption"]
    feat_range = m_cs["feature_range"]

    c1, c2 = st.columns([1, 1])
    with c1:
        product = st.selectbox("Product", ["Hand-moulded clay brick", "Machine-extruded clay brick", "Burnt clay fly ash brick"])
        preset = st.selectbox("Clay", ["Enter my own lab analysis"] + list(card["clay_presets"].keys()), index=1)
        base = card["clay_presets"].get(preset, card["clay_presets"]["Alluvial river clay"])
        ox = {}
        with st.expander("Clay analysis (wt %)", expanded=preset == "Enter my own lab analysis"):
            a, b = st.columns(2)
            for i, k in enumerate(["SiO2_pct", "Al2O3_pct", "Fe2O3_pct", "CaO_pct", "MgO_pct", "Na2O_K2O_pct", "SO3_pct", "LOI_pct"]):
                label = k.replace("_pct", "").replace("Na2O_K2O", "Na2O + K2O").replace("LOI", "Loss on ignition")
                ox[k] = (a if i % 2 == 0 else b).number_input(label, 0.0, 100.0, float(base[k]), 0.1)
        fly_ash = st.slider("Fly ash in the mix (%)", 0, 40, 30 if "fly ash" in product else 0) if "fly ash" in product else 0
    with c2:
        t_lo, t_hi = card["firing_range_by_product"][product]
        st.caption(f"Our data covers {t_lo}–{t_hi} °C for this product.")
        T = st.slider("Peak firing temperature (°C)", 800, 1200, int(round((t_lo + t_hi) / 20) * 10), 10)
        soak = st.slider("Soak time at peak (hours)", 1.0, 12.0, 8.0 if "Hand" in product else 5.0, 0.5)
        target = st.selectbox("Target IS 1077 class (N/mm²)", [3.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 30, 35], index=3)

    flux = ox["Fe2O3_pct"] + 1.5 * ox["Na2O_K2O_pct"] + 0.8 * (ox["CaO_pct"] + ox["MgO_pct"])
    row = dict(Hand_Moulded=int("Hand" in product), **ox, Flux_Index=flux, Fly_Ash_pct=fly_ash, Firing_Temp_C=T, Soak_h=soak)
    X = pd.DataFrame([row])[m_cs["features"]]

    # ----- "outside my data" check -----
    outside = [f"{f.replace('_pct', '').replace('_', ' ')} = {X[f].iloc[0]:g} (seen {lo:.1f} to {hi:.1f})"
               for f, (lo, hi) in feat_range.items() if f != "Firing_Temp_C" and not (lo <= X[f].iloc[0] <= hi)]
    if not (t_lo <= T <= t_hi):
        outside.append(f"Firing temperature = {T} °C (seen {t_lo} to {t_hi} °C for this product)")
    if outside:
        st.error("**Outside the range of our data, so no prediction is shown.** Test a sample instead.\n\n- " + "\n- ".join(outside))
        st.stop()
    if not (m_cs["gate_passed"] and m_wa["gate_passed"]):
        st.warning("The prediction models have not yet passed the quality gate. Showing typical ranges only.")
        st.stop()

    def predict(Xd):
        cs = np.exp(models["strength"].predict(Xd))
        wa = models["absorption"].predict(Xd)
        return cs, wa

    cs, wa = predict(X)
    cs_lo, cs_hi = cs[0] * np.exp(m_cs["interval_low"]), cs[0] * np.exp(m_cs["interval_high"])
    wa_lo, wa_hi = wa[0] + m_wa["interval_low"], wa[0] + m_wa["interval_high"]
    p_eff = models["efflorescence"].predict_proba(X)[0, 1]
    wa_limit = 15 if target > 12.5 else 20

    st.subheader("Predicted quality")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Compressive strength", f"{cs[0]:.1f} MPa", help="Middle estimate")
    k1.caption(f"Likely range {cs_lo:.1f}–{cs_hi:.1f} MPa")
    k2.metric("Likely IS class", f"{is_class(cs[0]):g}" if is_class(cs[0]) else "Below 3.5")
    k2.caption(f"Range: class {is_class(cs_lo):g} to {is_class(cs_hi):g}")
    k3.metric("24 h water absorption", f"{wa[0]:.1f} %")
    k3.caption(f"Likely range {wa_lo:.1f}–{wa_hi:.1f} % (limit {wa_limit} %)")
    risk = "High" if p_eff > 0.6 else "Medium" if p_eff > 0.3 else "Low"
    k4.metric("Efflorescence risk", risk)
    k4.caption(f"{p_eff * 100:.0f}% chance of moderate or worse")
    st.caption("Ranges cover 8 in 10 real results on plants the model had never seen.")

    # ----- firing window -----
    temps = np.arange(t_lo, t_hi + 1, 10)            # only temperatures the data covers
    Xs = pd.concat([X.assign(Firing_Temp_C=t) for t in temps], ignore_index=True)
    cs_s, wa_s = predict(Xs)
    sweep = pd.DataFrame({"Firing temperature (°C)": temps, "Predicted strength (MPa)": cs_s,
                          "Lower estimate (MPa)": cs_s * np.exp(m_cs["interval_low"]),
                          "Predicted absorption (%)": wa_s})
    ok = (sweep["Lower estimate (MPa)"] >= target) & (sweep["Predicted absorption (%)"] + m_wa["interval_high"] <= wa_limit)
    st.subheader("Firing window for your target")
    if ok.any():
        lo_t, hi_t = sweep.loc[ok, "Firing temperature (°C)"].min(), sweep.loc[ok, "Firing temperature (°C)"].max()
        edge = " (the top of our data; higher may work but is untested)" if hi_t >= temps.max() else ""
        window = f"at about **{lo_t} °C**" if lo_t == hi_t else f"between **{lo_t} and {hi_t} °C**"
        st.success(f"Fire {window}{edge}, soaking {soak:g} h, to reach class {target:g} "
                   f"with absorption under {wa_limit} % in most batches.")
    else:
        best = sweep.loc[sweep["Predicted strength (MPa)"].idxmax()]
        st.warning(f"This clay and process are unlikely to reach class {target:g} reliably. The best predicted strength is "
                   f"{best['Predicted strength (MPa)']:.1f} MPa at about {best['Firing temperature (°C)']:.0f} °C. "
                   "Try a lower target class, a fluxier clay, or machine extrusion.")
    st.line_chart(sweep.set_index("Firing temperature (°C)")[["Predicted strength (MPa)", "Lower estimate (MPa)"]])

    # ----- ceramic engineering warnings -----
    notes = []
    if ox["CaO_pct"] + ox["MgO_pct"] > 6:
        notes.append("CaO + MgO is above 6%: expect efflorescence. Grind the clay fine and fire above 900 °C so lime reacts.")
    if ox["CaO_pct"] > 5 and T < 900:
        notes.append("Lime-rich clay fired below 900 °C can leave free lime that swells later (lime blowing).")
    if ox["LOI_pct"] > 8 and T < 950:
        notes.append("High loss on ignition with low firing: risk of black core. Heat slowly between 400 and 700 °C with good air flow.")
    if ox["SO3_pct"] > 0.5:
        notes.append("Sulfate (SO3) above 0.5% raises efflorescence. Consider barium carbonate or washing the clay.")
    if len(sweep) and sweep["Predicted strength (MPa)"].idxmax() < len(sweep) - 1 and T > sweep.loc[sweep["Predicted strength (MPa)"].idxmax(), "Firing temperature (°C)"]:
        notes.append("Your temperature is past the predicted strength peak: over-firing can bloat and distort bricks.")
    if notes:
        st.subheader("Ceramic engineering notes")
        for n in notes:
            st.write("• " + n)
    st.info("Always confirm with IS 3495 tests on a trial batch before full production.")

# ===========================================================================
# PAGE 3 - QUICK CHECK
# ===========================================================================
elif page == "Quick quality check":
    st.title("Quick quality check of a delivery")
    st.write("No crushing machine on site? Weigh and measure a few bricks, soak them for 24 hours, and BrickAdvisor "
             "estimates their strength band. A lab test still has the final word.")
    mq = card["models"]["quick_class"]
    c1, c2, c3 = st.columns(3)
    t = c1.selectbox("Brick type", IS_CLASS_TYPES)
    fmt = c1.selectbox("Nominal size", ["Modular 190x90x90", "Non-modular 230x110x70"])
    L = c2.number_input("Average length (mm)", 150.0, 260.0, 228.0 if "230" in fmt else 189.0)
    W = c2.number_input("Average width (mm)", 70.0, 130.0, 109.0 if "230" in fmt else 90.0)
    H = c2.number_input("Average height (mm)", 50.0, 110.0, 70.0 if "230" in fmt else 90.0)
    dry = c3.number_input("Average dry mass (g)", 1000.0, 6000.0, 3100.0 if "230" in fmt else 2700.0, 10.0)
    wet = c3.number_input("Average mass after 24 h in water (g)", 1000.0, 7000.0, 3550.0 if "230" in fmt else 3100.0, 10.0)
    warp = c1.number_input("Largest warpage (mm)", 0.0, 10.0, 1.5, 0.1)
    eff = c1.selectbox("Efflorescence seen after drying", EFF_ORDER, index=1)

    wa = (wet - dry) / dry * 100
    nom_L = 230 if "230" in fmt else 190
    Xq = pd.DataFrame([dict(Envelope_Density_kg_m3=dry / (L * W * H) * 1e6, Water_Absorption_24h_pct=wa,
                            Length_Deviation_mm=L - nom_L, Warpage_mm=warp, Efflorescence_rank=EFF_RANK[eff], Brick_Type=t)])
    out = [f for f, (lo, hi) in mq["feature_range"].items() if not (lo <= Xq[f].iloc[0] <= hi)]
    if wet <= dry:
        st.error("The soaked mass must be higher than the dry mass.")
        st.stop()
    st.metric("24 h water absorption", f"{wa:.1f} %")
    if out:
        st.warning("Some readings are outside the data the model has seen (" + ", ".join(out) + "). Treat the estimate with care.")
    proba = models["quick"].predict_proba(Xq)[0]
    classes = models["quick"].classes_
    best = classes[proba.argmax()]
    st.subheader(f"Most likely strength band: {best}")
    st.bar_chart(pd.DataFrame({"Probability (%)": proba * 100}, index=classes))
    st.caption(f"This estimate was right {mq['accuracy'] * 100:.0f}% of the time on plants the model had never seen.")
    if wa > 20:
        st.error("Absorption is above 20%: fails IS 1077 for every class.")
    elif wa > 15:
        st.warning("Absorption is between 15 and 20%: acceptable only up to class 12.5.")

# ===========================================================================
# PAGE 4 - LIBRARY
# ===========================================================================
elif page == "Brick library":
    st.title("Brick library")
    t = st.selectbox("Brick type", list(lib.index))
    prof = type_profile(t)
    st.caption(f"Standard: {lib.loc[t, 'Standard']} · {prof['lots']} tested lots from {prof['plants']} plants in the data")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Median strength", f"{prof['strength'][1]:.1f} MPa")
    c2.metric("Median absorption", f"{prof['absorption'][1]:.1f} %")
    c3.metric("Density", f"{prof['density']:.0f} kg/m³")
    c4.metric("Mass per unit", f"{prof['mass']:.1f} kg")
    st.markdown(f"**How it is made.** {lib.loc[t, 'How_it_is_made']}")
    st.markdown(f"**Raw materials.** {lib.loc[t, 'Raw_materials']}")
    st.markdown(f"**Good for.** {lib.loc[t, 'Good_for']}")
    st.markdown(f"**Watch out for.** {lib.loc[t, 'Watch_out_for']}")
    st.markdown(f"**Environment.** {lib.loc[t, 'Eco_note']}")
    d = df[df["Brick_Type"] == t]
    st.subheader("Strength of tested lots")
    hist = np.histogram(d["Compressive_Strength_MPa"].dropna(), bins=15)
    st.bar_chart(pd.DataFrame({"Lots": hist[0]}, index=[f"{x:.1f}" for x in hist[1][:-1]]))
    cols = ["Apparent_Porosity_pct", "Bulk_Density_kg_m3", "Apparent_Specific_Gravity", "Saturation_Coefficient",
            "Firing_Shrinkage_pct", "Thermal_Conductivity_W_mK"]
    st.subheader("Ceramic properties (10th / 50th / 90th percentile)")
    st.dataframe(d[cols].quantile([.1, .5, .9]).T.round(3).rename(columns={.1: "P10", .5: "Median", .9: "P90"}),
                 width="stretch")

# ===========================================================================
# PAGE 5 - ABOUT
# ===========================================================================
else:
    st.title("About BrickAdvisor and its limits")
    st.markdown(f"""
BrickAdvisor is a final-year ceramic engineering project, NIT Rourkela.

**How it decides.** Rules from the Indian Standards remove bricks that cannot do the job. Test data describes the rest.
Trained models only rank options and predict quality, and only inside the range of data they have seen.

**Data.** {card['data_note']}
""")
    rows = []
    for name, m in card["models"].items():
        score = (f"error {m['MAPE_pct']}% (MAE {m['MAE']})" if "MAPE_pct" in m else f"MAE {m.get('MAE')}" if "MAE" in m
                 else f"AUC {m['AUC']}" if "AUC" in m else f"accuracy {m['accuracy']}")
        rows.append([name, m["model"], m.get("n_train"), score, "Passed" if m["gate_passed"] else "Not passed"])
    st.subheader("Model accuracy on unseen plants")
    st.dataframe(pd.DataFrame(rows, columns=["Model", "Method", "Training rows", "Score", "Quality gate"]), hide_index=True,
                 width="stretch")
    st.json(card["gate_targets"], expanded=False)
    st.markdown("""
**What it does not do**
- It does not design walls or buildings. Load-bearing walls need a structural engineer (IS 1905).
- It does not certify bricks. Only IS 3495 lab tests can do that.
- Its rules use IS 1077:1992 values; check them against IS 1077:2025.
""")
