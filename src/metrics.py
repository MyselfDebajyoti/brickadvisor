"""
Ceramic engineering formulas used by the EDA, the training and the website.
You don't run this file directly - other scripts import it.

Every formula is the standard one from IS 3495 / IS 1528 / ASTM C20 / ASTM C67.
Symbols (from the lab register):
  D  = oven-dry mass (g)            W24 = mass after 24 h cold-water soak (g)
  Wb = mass after 5 h boiling (g)   S   = mass suspended in water (g)
  P  = failure load in the compression test (kN)
"""
import numpy as np
import pandas as pd

IS_CLASSES = [3.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 30, 35]          # IS 1077, N/mm2
EFF_ORDER = ["Nil", "Slight", "Moderate", "Heavy", "Serious"]
IS_CLASS_TYPES = ["Burnt clay - hand-moulded", "Burnt clay - machine extruded", "Burnt clay - perforated/hollow",
                  "Burnt clay fly ash", "Fly ash-lime-gypsum (FAL-G)"]
SOLID_FIRED = ["Burnt clay - hand-moulded", "Burnt clay - machine extruded", "Heavy-duty engineering clay",
               "Burnt clay fly ash"]


def add_ceramic_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add every derived property to a table of raw lab readings."""
    d = df.copy()
    D, W24, Wb, S, P = d["Dry_Mass_g"], d["Mass_24h_Soak_g"], d["Mass_5h_Boil_g"], d["Suspended_Mass_g"], d["Failure_Load_kN"]

    # --- water tests ---
    d["Water_Absorption_24h_pct"] = (W24 - D) / D * 100            # IS 3495 Part 2
    d["Boiling_Absorption_5h_pct"] = (Wb - D) / D * 100            # ASTM C67
    d["Saturation_Coefficient"] = (W24 - D) / (Wb - D)             # frost-durability index (C/B ratio)

    # --- Archimedes method (IS 1528 / ASTM C20) ---
    V = Wb - S                                                     # bulk volume, cm3 (water = 1 g/cm3)
    d["Apparent_Porosity_pct"] = (Wb - D) / V * 100                # open pores as % of the volume
    d["Bulk_Density_kg_m3"] = D / V * 1000
    d["Apparent_Specific_Gravity"] = D / (D - S)                   # density of the solid + closed pores
    d["Gross_Density_kg_m3"] = d["Bulk_Density_kg_m3"] * (1 - d["Perforation_pct"].fillna(0) / 100)

    # --- mechanical ---
    d["Bed_Area_mm2"] = d["Length_mm"] * d["Width_mm"]
    d["Compressive_Strength_MPa"] = P * 1000 / d["Bed_Area_mm2"]   # IS 3495 Part 1 (gross area)
    d["Specific_Strength_kNm_per_kg"] = d["Compressive_Strength_MPa"] / d["Gross_Density_kg_m3"] * 1000

    # --- firing ---
    if "Green_Length_mm" in d:
        d["Firing_Shrinkage_pct"] = (d["Green_Length_mm"] - d["Length_mm"]) / d["Green_Length_mm"] * 100
    d["Unit_Mass_kg"] = D / 1000

    # --- dimensions vs nominal ---
    nom = d["Size_Format"].str.extract(r"(\d+)x(\d+)x(\d+)").astype(float)
    d["Length_Deviation_mm"] = d["Length_mm"] - nom[0]
    d["Width_Deviation_mm"] = d["Width_mm"] - nom[1]
    d["Height_Deviation_mm"] = d["Height_mm"] - nom[2]
    return d


def add_chemistry_metrics(d: pd.DataFrame) -> pd.DataFrame:
    """Ratios a ceramic engineer reads from a clay analysis."""
    d = d.copy()
    if "Fe2O3_pct" in d:
        d["Flux_Index"] = d["Fe2O3_pct"] + 1.5 * d["Na2O_K2O_pct"] + 0.8 * (d["CaO_pct"] + d["MgO_pct"])
        d["Silica_Alumina_Ratio"] = d["SiO2_pct"] / d["Al2O3_pct"]
        d["CaO_plus_MgO_pct"] = d["CaO_pct"] + d["MgO_pct"]
        d["Total_Flux_pct"] = d["Fe2O3_pct"] + d["Na2O_K2O_pct"] + d["CaO_pct"] + d["MgO_pct"]
    return d


def is_class(strength):
    """Highest IS 1077 class whose minimum strength the lot meets (0 = below class 3.5)."""
    if pd.isna(strength):
        return np.nan
    ok = [c for c in IS_CLASSES if strength >= c]
    return ok[-1] if ok else 0.0


def add_standard_checks(d: pd.DataFrame) -> pd.DataFrame:
    """IS 1077 class and pass/fail checks, and the ASTM C62 grade."""
    d = d.copy()
    d["IS_Class"] = d["Compressive_Strength_MPa"].map(is_class)
    applies = d["Brick_Type"].isin(IS_CLASS_TYPES)
    high = d["IS_Class"] > 12.5
    wa_limit = np.where(high, 15, 20)
    eff_limit = np.where(high, 1, 2)                       # Slight above class 12.5, Moderate below
    eff_idx = d["Efflorescence"].map({e: i for i, e in enumerate(EFF_ORDER)})
    d["IS_Absorption_OK"] = np.where(applies, d["Water_Absorption_24h_pct"] <= wa_limit, np.nan)
    d["IS_Efflorescence_OK"] = np.where(applies, eff_idx <= eff_limit, np.nan)
    d["IS_All_Checks_OK"] = np.where(applies, (d["IS_Absorption_OK"] == 1) & (d["IS_Efflorescence_OK"] == 1) & (d["IS_Class"] >= 3.5), np.nan)

    def astm(r):
        if r["Brick_Type"] not in SOLID_FIRED or pd.isna(r["Boiling_Absorption_5h_pct"]):
            return np.nan
        cs, b, cb = r["Compressive_Strength_MPa"], r["Boiling_Absorption_5h_pct"], r["Saturation_Coefficient"]
        if cs >= 20.7 and b <= 17 and cb <= 0.78:
            return "SW"
        if cs >= 17.2 and b <= 22 and cb <= 0.88:
            return "MW"
        return "NW" if cs >= 10.3 else "Below NW"
    d["ASTM_C62_Grade"] = d.apply(astm, axis=1)
    return d


def weibull_modulus(strengths):
    """Weibull modulus m: how consistent a brick's strength is. Higher m = more reliable.
    Ceramics: m of 5-10 is typical for bricks; m > 15 is very consistent."""
    s = np.sort(np.asarray(strengths, dtype=float))
    s = s[~np.isnan(s) & (s > 0)]
    n = len(s)
    if n < 8:
        return np.nan
    F = (np.arange(1, n + 1) - 0.5) / n                      # median-rank probability
    x, y = np.log(s), np.log(np.log(1 / (1 - F)))
    m, _ = np.polyfit(x, y, 1)
    return m
