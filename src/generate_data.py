"""
STEP 1 - Generate a realistic sample dataset of brick test results.

What this script makes (in the data/ folder):
  plants.csv       one row per brick plant (kiln): location, kiln type and the
                   lab analysis of its raw clay (oxides, loss on ignition, grain size)
  brick_tests.csv  one row per tested lot of bricks: the RAW readings a lab
                   writes down (dimensions, masses, failure load, ...)

Why it looks like real data:
  * bricks come from 47 plants, and each plant has its own clay and kiln habits
  * a lab records raw readings, not finished results - the EDA script turns
    them into porosity, density, absorption and strength, as a ceramic engineer would
  * firing temperature varies with the kiln (clamp kilns are uneven, tunnel kilns are even)
  * there is measurement noise, some tests were not done (blank cells), and a few
    typing mistakes - just like a real lab register. The EDA script finds and removes them.

IMPORTANT: this is still SYNTHETIC data, built from Indian Standard limits and
textbook ceramic relationships. Say so in your report. Replace it with real lab
and literature data before giving real advice.

Run it with:   python src/generate_data.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
rng = np.random.default_rng(42)          # fixed seed: the same data every time

# ---------------------------------------------------------------------------
# Raw-material "recipes": typical clay chemistry by source (mean, spread), wt%
# ---------------------------------------------------------------------------
CLAY_SOURCES = {
    "Alluvial river clay": dict(SiO2=(62, 3), Al2O3=(15.5, 1.5), Fe2O3=(6.0, 0.9), CaO=(2.2, 1.0), MgO=(1.5, 0.4),
                                Na2O_K2O=(3.4, 0.5), SO3=(0.30, 0.20), LOI=(6.5, 1.2), Clay=(30, 5), Silt=(45, 6)),
    "Red soil clay":       dict(SiO2=(60, 3), Al2O3=(17, 1.5), Fe2O3=(8.0, 1.2), CaO=(1.2, 0.5), MgO=(1.0, 0.3),
                                Na2O_K2O=(2.6, 0.5), SO3=(0.20, 0.10), LOI=(7.0, 1.2), Clay=(32, 5), Silt=(35, 6)),
    "Lateritic clay":      dict(SiO2=(50, 4), Al2O3=(21, 2.0), Fe2O3=(11.0, 1.8), CaO=(0.6, 0.3), MgO=(0.5, 0.2),
                                Na2O_K2O=(1.4, 0.4), SO3=(0.10, 0.08), LOI=(10, 1.5), Clay=(36, 5), Silt=(30, 6)),
    "Calcareous clay":     dict(SiO2=(52, 3), Al2O3=(13, 1.5), Fe2O3=(5.0, 0.8), CaO=(9.0, 2.0), MgO=(2.5, 0.7),
                                Na2O_K2O=(3.0, 0.5), SO3=(0.60, 0.30), LOI=(11, 1.5), Clay=(28, 5), Silt=(42, 6)),
    "Fireclay":            dict(SiO2=(55, 3), Al2O3=(36, 3.0), Fe2O3=(1.8, 0.4), CaO=(0.4, 0.15), MgO=(0.4, 0.10),
                                Na2O_K2O=(1.3, 0.3), SO3=(0.05, 0.03), LOI=(0.4, 0.15), Clay=(45, 5), Silt=(30, 5)),
    "Bauxite-alumina mix": dict(SiO2=(22, 4), Al2O3=(70, 4.0), Fe2O3=(1.8, 0.4), CaO=(0.4, 0.15), MgO=(0.3, 0.10),
                                Na2O_K2O=(0.6, 0.2), SO3=(0.03, 0.02), LOI=(0.3, 0.10), Clay=(40, 5), Silt=(30, 5)),
}

# ---------------------------------------------------------------------------
# Brick types: how many plants make each, lots tested per plant, and process
# ---------------------------------------------------------------------------
TYPES = {
    # name:                              (plants, lots, family,     process,                      kilns)
    "Burnt clay - hand-moulded":         (12, 20, "Fired",     "Soft-mud hand moulding",      ["Clamp", "Bull's trench kiln", "Zig-zag kiln"]),
    "Burnt clay - machine extruded":     (7, 20,  "Fired",     "Stiff extrusion, wire-cut",   ["Hoffmann kiln", "Tunnel kiln", "Zig-zag kiln"]),
    "Heavy-duty engineering clay":       (2, 15,  "Fired",     "Stiff extrusion, hard fired", ["Tunnel kiln"]),
    "Burnt clay - perforated/hollow":    (3, 15,  "Fired",     "Extruded with cores",         ["Tunnel kiln", "Hoffmann kiln"]),
    "Burnt clay fly ash":                (4, 15,  "Fired",     "Clay + fly ash, extruded",    ["Zig-zag kiln", "Hoffmann kiln"]),
    "Fly ash-lime-gypsum (FAL-G)":       (6, 20,  "Chemical",  "Hydraulic press",             ["Water cured", "Steam cured"]),
    "Calcium silicate (sand-lime)":      (2, 15,  "Chemical",  "Hydraulic press",             ["Autoclave"]),
    "AAC block":                         (3, 20,  "Chemical",  "Aerated casting, wire-cut",   ["Autoclave"]),
    "Solid concrete block":              (3, 15,  "Hydraulic", "Vibro-press",                 ["Moist cured"]),
    "Compressed stabilised earth block": (2, 15,  "Hydraulic", "Manual/hydraulic press",      ["Moist cured"]),
    "Fireclay refractory":               (2, 15,  "Refractory", "Semi-dry pressed",           ["Tunnel kiln"]),
    "High-alumina refractory":           (1, 15,  "Refractory", "Semi-dry pressed",           ["Tunnel kiln"]),
}
REGIONS = ["Odisha", "West Bengal", "Jharkhand", "Chhattisgarh", "Andhra Pradesh"]
KILN_SPREAD = {"Clamp": 40, "Bull's trench kiln": 30, "Zig-zag kiln": 22, "Hoffmann kiln": 18, "Tunnel kiln": 8}
EFF = ["Nil", "Slight", "Moderate", "Heavy", "Serious"]


def draw_clay(source):
    """Draw one plant's clay analysis around the typical values of its source."""
    c = {k: max(rng.normal(m, s), 0.02) for k, (m, s) in CLAY_SOURCES[source].items()}
    c["Sand"] = max(100 - c["Clay"] - c["Silt"], 5)
    c["Plasticity_Index"] = 0.45 * c["Clay"] + rng.normal(0, 2)   # more clay fraction -> more plastic
    return c


def flux_index(c):
    """Fluxes form glass when fired; the more flux, the lower the vitrification temperature."""
    return c["Fe2O3"] + 1.5 * c["Na2O_K2O"] + 0.8 * (c["CaO"] + c["MgO"])


def fire(c, T, soak, ap_max, ap_min, s0, defect):
    """Physics-style model of a fired brick: temperature -> porosity -> strength."""
    F = flux_index(c)
    Tv = 1085 - 7 * (F - 14) + 4 * (c["Al2O3"] - 16)          # vitrification mid-point, deg C
    v = 1 / (1 + np.exp(-((T - Tv) / 45 + 0.25 * np.log(soak))))  # 0 = raw, 1 = fully vitrified
    ap = ap_max - (ap_max - ap_min) * v + 0.35 * max(c["CaO"] - 3, 0) + rng.normal(0, 1.4)
    ap = float(np.clip(ap, 1.5, 45))
    bloat = 0.25 * max(T - (Tv + 80), 0)                          # over-firing traps gas
    closed = float(np.clip(1.5 + 3 * v + bloat + rng.normal(0, 0.5), 0.5, 25))
    bd = 2.65 * (1 - (ap + closed) / 100)                          # g/cm3
    cs = s0 * np.exp(-7.0 * (ap + closed) / 100) * defect          # Ryshkewitch-type law
    cb = float(np.clip(0.60 + 0.27 * (1 - v) + rng.normal(0, 0.03), 0.5, 0.95))
    shrink = float(np.clip(1.5 + 6.5 * v - 0.35 * bloat + 0.08 * (c["Al2O3"] - 15) + rng.normal(0, 0.5), 0.3, 12))
    return dict(v=v, AP=ap, BD=bd, CS=cs, CB=cb, Shrink=shrink)


def lab_readings(L, W, H, perf, BD, AP, CB, CS):
    """Turn true properties into what a lab actually records (grams, kN)."""
    V = L * W * H / 1000 * (1 - perf / 100)            # solid volume, cm3
    D = BD * V                                         # oven-dry mass, g
    Wb = D + AP / 100 * V                              # mass after 5 h boiling, g (open pores full)
    S = Wb - V                                         # mass suspended in water, g (Archimedes)
    W24 = D + CB * (Wb - D)                            # mass after 24 h cold soak, g
    P = CS * L * W / 1000                              # failure load on the bed face, kN
    noise = lambda x, r: x * rng.normal(1, r)          # small reading errors
    return dict(Dry_Mass_g=round(noise(D, 0.003), 1), Mass_24h_Soak_g=round(noise(W24, 0.003), 1),
                Mass_5h_Boil_g=round(noise(Wb, 0.003), 1), Suspended_Mass_g=round(noise(S, 0.004), 1),
                Failure_Load_kN=round(noise(P, 0.02), 1))


plants, tests = [], []
pid = 0
for btype, (n_plants, n_lots, family, process, kilns) in TYPES.items():
    for _ in range(n_plants):
        pid += 1
        plant_id = f"P{pid:02d}"
        kiln = rng.choice(kilns)
        region = rng.choice(REGIONS)
        # ---------------- clay source for this plant ----------------
        if family == "Refractory":
            source = "Fireclay" if btype.startswith("Fireclay") else "Bauxite-alumina mix"
        elif family == "Fired":
            p = [0.5, 0.2, 0.15, 0.15] if btype != "Heavy-duty engineering clay" else [0.4, 0.6, 0, 0]
            source = rng.choice(["Alluvial river clay", "Red soil clay", "Lateritic clay", "Calcareous clay"], p=p)
        elif btype == "Compressed stabilised earth block":
            source = rng.choice(["Red soil clay", "Lateritic clay"])
        else:
            source = None                               # no clay in these products
        clay = draw_clay(source) if source else {}
        plant = dict(Plant_ID=plant_id, Region=region, Brick_Type=btype, Kiln_or_Curing=kiln, Clay_Source=source or "None (no clay)")
        if clay:
            plant.update({f"{k}_pct": round(v, 2) for k, v in clay.items() if k not in ("Clay", "Silt", "Sand", "Plasticity_Index")})
            plant.update(Clay_Fraction_pct=round(clay["Clay"], 1), Silt_pct=round(clay["Silt"], 1),
                         Sand_pct=round(clay["Sand"], 1), Plasticity_Index=round(clay["Plasticity_Index"], 1))
        plants.append(plant)

        # ---------------- plant habits ----------------
        plant_effect = rng.lognormal(0, 0.08)            # some plants are simply better run than others
        fly_ash = rng.uniform(20, 40) if btype == "Burnt clay fly ash" else 0
        if family in ("Fired", "Refractory"):
            T_rng = {"Burnt clay - hand-moulded": (870, 980), "Burnt clay - machine extruded": (960, 1060),
                     "Heavy-duty engineering clay": (1070, 1130), "Burnt clay - perforated/hollow": (960, 1060),
                     "Burnt clay fly ash": (960, 1050), "Fireclay refractory": (1280, 1380),
                     "High-alumina refractory": (1450, 1530)}[btype]
            T_plant = rng.uniform(*T_rng)
        fmt = rng.choice(["Modular 190x90x90", "Non-modular 230x110x70"], p=[0.3, 0.7])
        mix = dict(lime=rng.uniform(8, 15), gyp=rng.uniform(2, 7), cem=rng.uniform(8, 15), steam=kiln == "Steam cured",
                   rho_aac=rng.uniform(500, 750), csb_cem=rng.uniform(5, 10), press=rng.uniform(9, 14), sl_lime=rng.uniform(6, 10))

        for lot in range(n_lots):
            date = pd.Timestamp("2025-04-01") + pd.Timedelta(days=int(rng.integers(0, 600)))
            rec = dict(Lot_ID=f"{plant_id}-L{lot + 1:02d}", Plant_ID=plant_id, Test_Date=date.date().isoformat(),
                       Brick_Type=btype, Process=process, Kiln_or_Curing=kiln)
            # small batch-to-batch variation of the clay around the plant's analysis
            c = {k: v * rng.normal(1, 0.03) for k, v in clay.items()} if clay else {}
            perf = 0.0

            if family in ("Fired", "Refractory"):
                spread = KILN_SPREAD.get(kiln, 10)
                T_true = T_plant + rng.normal(0, spread)                 # where the brick sat in the kiln
                soak = {"Clamp": 10, "Bull's trench kiln": 8, "Zig-zag kiln": 6, "Hoffmann kiln": 5, "Tunnel kiln": 3}[kiln]
                soak = float(max(1, soak * rng.normal(1, 0.15)))
                if btype == "Burnt clay - hand-moulded":
                    pr = fire(c, T_true, soak, 34, 8, 190, rng.normal(0.52, 0.07))
                elif btype == "Heavy-duty engineering clay":
                    pr = fire(c, T_true, soak, 34, 3, 190, rng.normal(0.78, 0.05))
                elif btype == "Burnt clay fly ash":
                    c2 = dict(c)
                    for k, fav in dict(SiO2=56, Al2O3=27, Fe2O3=5.5, CaO=1.8, MgO=0.8, Na2O_K2O=1.4, SO3=0.3).items():
                        c2[k] = c[k] * (1 - fly_ash / 100) + fav * fly_ash / 100
                    pr = fire(c2, T_true, soak, 34 + 0.05 * fly_ash, 8, 175, rng.normal(0.8, 0.07))
                elif family == "Refractory":
                    mid = (T_plant if btype.startswith("Fireclay") else T_plant)
                    v = 1 / (1 + np.exp(-(T_true - mid) / 50))
                    ap = float(np.clip((30 if btype.startswith("Fireclay") else 26) - 14 * v + rng.normal(0, 1.2), 10, 32))
                    rho_s = 2.70 + 0.012 * (c["Al2O3"] - 30)
                    bd = rho_s * (1 - (ap + 2) / 100)
                    s0 = 150 if btype.startswith("Fireclay") else 250
                    pr = dict(v=v, AP=ap, BD=bd, CS=s0 * np.exp(-6 * (ap + 2) / 100), CB=0.75, Shrink=1 + 3 * v)
                else:   # machine extruded and perforated
                    pr = fire(c, T_true, soak, 34, 6, 190, rng.normal(0.85, 0.06))
                if btype == "Burnt clay - perforated/hollow":
                    perf = rng.uniform(15, 25) if rng.random() < 0.6 else rng.uniform(30, 40)
                    pr["CS"] *= (1 - perf / 100) * 0.92                # strength on the GROSS area
                pr["CS"] *= plant_effect * rng.lognormal(0, 0.12)
                if family == "Refractory":
                    fmt = "Refractory 230x114x76"
                L, W, H = {"Modular 190x90x90": (190, 90, 90), "Non-modular 230x110x70": (230, 110, 70),
                           "Refractory 230x114x76": (230, 114, 76)}[fmt]
                sd = 3.0 if "hand" in btype else 1.0
                L, W, H = L - 2 * ("hand" in btype) + rng.normal(0, sd), W + rng.normal(0, sd * 0.7), H + rng.normal(0, sd * 0.6)
                green_L = L / (1 - pr["Shrink"] / 100)
                rec.update(Size_Format=fmt, Perforation_pct=round(perf, 1), Firing_Temp_C=int(round(T_true + rng.normal(0, 10), -1)),
                           Soak_h=round(soak, 1), Fly_Ash_pct=round(fly_ash, 1) if fly_ash else np.nan,
                           Green_Length_mm=round(green_L, 1))
                rec.update(Length_mm=round(L, 1), Width_mm=round(W, 1), Height_mm=round(H, 1))
                rec.update(lab_readings(L, W, H, perf, pr["BD"], pr["AP"], pr["CB"], pr["CS"]))
                # observations
                s = 0.2 * c["CaO"] + 0.25 * c["MgO"] + 1.2 * c["SO3"] + 1.2 * (1 - pr["v"]) + rng.normal(0, 0.5)
                rec["Efflorescence"] = "Nil" if family == "Refractory" else EFF[int(np.digitize(s, [1.6, 2.6, 3.6, 4.6]))]
                if family == "Refractory":
                    rec["Colour"] = "Buff/Cream"
                elif T_true < 870:
                    rec["Colour"] = "Pale red (underfired)"
                elif c["CaO"] > 6.5:
                    rec["Colour"] = "Buff/Yellow"
                elif pr["v"] > 0.85:
                    rec["Colour"] = "Dark red/Brown"
                else:
                    rec["Colour"] = "Red"
                rec["Black_Core"] = "Yes" if (c["LOI"] > 8 and T_true < 950 and rng.random() < 0.6) else "No"
                rec["Warpage_mm"] = round(abs(rng.normal(2.5 if "hand" in btype else 0.8, 0.8 if "hand" in btype else 0.4)), 1)
                if family == "Refractory":
                    rec["PCE_Orton_Cone"] = int(round(22 + 0.25 * c["Al2O3"] - 0.8 * c["Na2O_K2O"])) if btype.startswith("Fireclay") \
                        else int(round(33 + 0.05 * c["Al2O3"]))
                bd_gross = pr["BD"] * (1 - perf / 100)
            else:
                # --------- unfired products: strength from the mix and curing ---------
                if btype.startswith("Fly ash-lime"):
                    lime, gyp = mix["lime"] * rng.normal(1, 0.05), mix["gyp"] * rng.normal(1, 0.05)
                    days = int(rng.choice([14, 28]))
                    cs = (1.2 + 0.55 * lime + 0.35 * gyp + 2.0 * mix["steam"] + 1.2 * (days == 28)) * plant_effect * rng.lognormal(0, 0.12)
                    bd = float(np.clip(1.50 + 0.016 * cs + rng.normal(0, 0.04), 1.45, 1.9))
                    wa = float(np.clip(25 - 0.75 * cs + rng.normal(0, 1.2), 8, 26))
                    rec.update(Fly_Ash_pct=round(100 - lime - gyp - 20, 1), Lime_pct=round(lime, 1), Gypsum_pct=round(gyp, 1),
                               Sand_pct=20.0, Curing_Days=days, Size_Format=fmt)
                    eff = EFF[int(np.digitize(0.25 * gyp + rng.normal(0, 0.6), [1.2, 2.2, 3.2, 4.2]))]
                    L, W, H = {"Modular 190x90x90": (190, 90, 90), "Non-modular 230x110x70": (230, 110, 70)}[fmt]
                elif btype.startswith("Calcium silicate"):
                    lime = mix["sl_lime"] * rng.normal(1, 0.05)
                    cs = (0.9 * lime + 0.8 * mix["press"] - 4) * plant_effect * rng.lognormal(0, 0.12)
                    bd = float(np.clip(1.62 + 0.012 * cs + rng.normal(0, 0.04), 1.6, 2.0))
                    wa = float(np.clip(19 - 0.4 * cs + rng.normal(0, 1), 7, 20))
                    rec.update(Lime_pct=round(lime, 1), Sand_pct=round(100 - lime, 1), Curing_Days=1, Size_Format=fmt)
                    eff = rng.choice(EFF[:2], p=[0.85, 0.15])
                    L, W, H = {"Modular 190x90x90": (190, 90, 90), "Non-modular 230x110x70": (230, 110, 70)}[fmt]
                elif btype == "AAC block":
                    rho = mix["rho_aac"] * rng.normal(1, 0.03)
                    cs = 8.5e-6 * rho ** 2 * plant_effect * rng.lognormal(0, 0.1)
                    bd = rho / 1000
                    wa = 100 * 0.32 * (1 - rho / 2400) * 1000 / rho * rng.normal(1, 0.06)
                    rec.update(Size_Format="AAC 600x200x150", Curing_Days=1)
                    eff = "Nil"
                    L, W, H = 600, 200, 150
                elif btype == "Solid concrete block":
                    cem = mix["cem"] * rng.normal(1, 0.04)
                    cs = (0.95 * cem - 3.5) * plant_effect * rng.lognormal(0, 0.13)
                    bd = float(np.clip(1.78 + 0.02 * cs + rng.normal(0, 0.05), 1.75, 2.3))
                    wa = float(np.clip(11 - 0.35 * cs + rng.normal(0, 0.8), 3.5, 12))
                    rec.update(Cement_pct=round(cem, 1), Curing_Days=28, Size_Format="Concrete block 400x200x150")
                    eff = rng.choice(EFF[:3], p=[0.6, 0.3, 0.1])
                    L, W, H = 400, 200, 150
                else:  # CSEB
                    cem = mix["csb_cem"] * rng.normal(1, 0.05)
                    cs = (0.55 * cem - 0.6) * plant_effect * rng.lognormal(0, 0.15)
                    bd = float(np.clip(1.72 + 0.03 * cs + rng.normal(0, 0.05), 1.65, 2.0))
                    wa = float(np.clip(16.5 - 0.7 * cs + rng.normal(0, 1), 8, 18))
                    rec.update(Cement_pct=round(cem, 1), Curing_Days=28, Size_Format="CSEB 240x115x90")
                    eff = rng.choice(EFF[:3], p=[0.5, 0.35, 0.15])
                    L, W, H = 240, 115, 90
                L, W, H = L + rng.normal(0, 1), W + rng.normal(0, 0.7), H + rng.normal(0, 0.6)
                rec.update(Length_mm=round(L, 1), Width_mm=round(W, 1), Height_mm=round(H, 1), Perforation_pct=0.0)
                cb = float(np.clip(rng.normal(0.88, 0.03), 0.8, 0.97))   # cement/lime products fill quickly
                ap = wa / cb * bd                                       # open porosity consistent with absorption
                rec.update(lab_readings(L, W, H, 0, bd, ap, cb, cs))
                rec.update(Efflorescence=eff, Colour="Grey" if btype != "Compressed stabilised earth block" else "Earth red",
                           Black_Core="No", Warpage_mm=round(abs(rng.normal(0.5, 0.3)), 1))
                bd_gross = bd
            # thermal conductivity is only measured on some lots
            if rng.random() < 0.25:
                rec["Thermal_Conductivity_W_mK"] = round(0.07 * np.exp(1.3 * bd_gross) * rng.lognormal(0, 0.06), 3)
            tests.append(rec)

plants = pd.DataFrame(plants)
tests = pd.DataFrame(tests)

# ---------------------------------------------------------------------------
# Real registers are messy: tests not done, and a few typing mistakes
# ---------------------------------------------------------------------------
idx = tests.sample(frac=0.03, random_state=1).index          # boiling test skipped for 3% of lots
tests.loc[idx, "Mass_5h_Boil_g"] = np.nan
idx = tests.sample(frac=0.01, random_state=2).index          # crushing test not done for 1%
tests.loc[idx, "Failure_Load_kN"] = np.nan
err = tests.sample(n=10, random_state=3).index               # 10 typing mistakes
tests.loc[err[:4], "Dry_Mass_g"] = (tests.loc[err[:4], "Dry_Mass_g"] / 1000).round(3)   # written in kg, not g
tests.loc[err[4:7], "Failure_Load_kN"] = tests.loc[err[4:7], "Failure_Load_kN"] * 10      # extra zero typed
tests.loc[err[7:], "Length_mm"] = tests.loc[err[7:], "Length_mm"] / 10                   # written in cm, not mm

col_order = ["Lot_ID", "Plant_ID", "Test_Date", "Brick_Type", "Process", "Kiln_or_Curing", "Size_Format",
             "Perforation_pct", "Firing_Temp_C", "Soak_h", "Curing_Days", "Fly_Ash_pct", "Lime_pct", "Gypsum_pct",
             "Cement_pct", "Sand_pct", "Green_Length_mm", "Length_mm", "Width_mm", "Height_mm", "Warpage_mm",
             "Dry_Mass_g", "Mass_24h_Soak_g", "Mass_5h_Boil_g", "Suspended_Mass_g", "Failure_Load_kN",
             "Thermal_Conductivity_W_mK", "PCE_Orton_Cone", "Efflorescence", "Colour", "Black_Core"]
tests = tests[[c for c in col_order if c in tests.columns]]
plants.to_csv(DATA / "plants.csv", index=False)
tests.to_csv(DATA / "brick_tests.csv", index=False)
print(f"Saved data/plants.csv       ({len(plants)} plants)")
print(f"Saved data/brick_tests.csv  ({len(tests)} tested lots, {tests.shape[1]} columns)")
