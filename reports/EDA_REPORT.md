# EDA report - BrickAdvisor sample dataset

> The data is SYNTHETIC (made by src/generate_data.py). Numbers show the method, not facts about real bricks.

* Dataset: **845 tested lots** from **47 plants**, 12 brick types.
* Cleaning: **10 problems** found in the raw register (unit mistakes, impossible masses, extra zeros); see `reports/cleaning_log.csv`.

## Key findings

1. **Strength by type:** mean strength runs from 3.4 MPa (AAC block) to 62.6 MPa (High-alumina refractory). The types differ significantly (Kruskal-Wallis p = 2.4e-123).
2. **Porosity controls strength:** for solid fired bricks, ln(strength) = ln(154.4) - 8.24 x porosity (R2 = 0.79).
3. **Firing closes pores:** every +100 C lowers apparent porosity by 6.8 points, and every +1 wt% of flux index by 0.40 points (R2 = 0.65).
4. **Efflorescence:** 95% of fired lots from clays with CaO + MgO above 6% show moderate or worse efflorescence, against 14% of the rest (p = 3.3e-41).
5. **Size accuracy:** hand-moulded bricks vary 3.0 mm in length against 1.0 mm for extruded (Levene p = 3.0e-21).
6. **Reliability (Weibull modulus):** the most consistent type is High-alumina refractory (m = 8.4); hand-moulded clay has m = 4.2.

## IS 1077 compliance (all checks)

* Burnt clay - hand-moulded: 82% of lots pass
* Burnt clay - machine extruded: 75% of lots pass
* Burnt clay - perforated/hollow: 91% of lots pass
* Burnt clay fly ash: 93% of lots pass
* Fly ash-lime-gypsum (FAL-G): 95% of lots pass

## Ceramic properties by type

| Brick_Type                        |   Apparent_porosity_pct |   Bulk_density_kg_m3 |   Apparent_specific_gravity |   Saturation_coefficient |   Boiling_absorption_pct |   Firing_shrinkage_pct |   Specific_strength |   Strength_CV_pct |   Weibull_modulus |   Unit_mass_kg |
|:----------------------------------|------------------------:|---------------------:|----------------------------:|-------------------------:|-------------------------:|-----------------------:|--------------------:|------------------:|------------------:|---------------:|
| AAC block                         |                   26.83 |               619    |                        0.85 |                     0.88 |                    44.37 |                 nan    |                5.33 |             27.43 |              4.41 |          11.17 |
| Burnt clay - hand-moulded         |                   32.26 |              1750.74 |                        2.58 |                     0.85 |                    18.51 |                   2.12 |                5.72 |             31.19 |              4.24 |           2.97 |
| Burnt clay - machine extruded     |                   25.28 |              1913.49 |                        2.56 |                     0.78 |                    13.34 |                   3.59 |               12.32 |             29.96 |              4.27 |           3.26 |
| Burnt clay - perforated/hollow    |                   28.32 |              1844.48 |                        2.58 |                     0.81 |                    15.52 |                   3.11 |                8.88 |             28.81 |              4.33 |           2.36 |
| Burnt clay fly ash                |                   33.58 |              1711.74 |                        2.58 |                     0.86 |                    19.67 |                   2.53 |                6.59 |             20.34 |              6.04 |           2.93 |
| Calcium silicate (sand-lime)      |                   28.94 |              1756.52 |                        2.48 |                     0.87 |                    16.5  |                 nan    |                5.86 |             23.96 |              4.97 |           3.12 |
| Compressed stabilised earth block |                   28.51 |              1849.17 |                        2.59 |                     0.87 |                    15.42 |                 nan    |                2.24 |             17.97 |              6.59 |           4.59 |
| Fireclay refractory               |                   22.9  |              2059.6  |                        2.67 |                     0.74 |                    11.14 |                   2.54 |               16.36 |             17.33 |              6.95 |           4.11 |
| Fly ash-lime-gypsum (FAL-G)       |                   31.96 |              1682.08 |                        2.48 |                     0.88 |                    19.02 |                 nan    |                6.52 |             16.41 |              7.57 |           2.72 |
| Heavy-duty engineering clay       |                   14.84 |              2168    |                        2.54 |                     0.71 |                     6.88 |                   5.58 |               19.63 |             26.85 |              4.73 |           3.33 |
| High-alumina refractory           |                   19.23 |              2569.09 |                        3.18 |                     0.76 |                     7.5  |                   2.45 |               24.43 |             13.99 |              8.45 |           5.12 |
| Solid concrete block              |                   16.71 |              2002.74 |                        2.4  |                     0.89 |                     8.36 |                 nan    |                5.45 |             14.82 |              8.14 |          23.99 |

## Figures

All charts are in the `figures/` folder (01 to 16).