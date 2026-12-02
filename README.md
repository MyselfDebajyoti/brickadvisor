# BrickAdvisor

A data-driven tool that helps people **choose** the right construction brick and helps brick makers **make** it.
Final-year Ceramic Engineering project, NIT Rourkela.

* **Buyers** say what they are building. They get the brick types that suit it, the properties to insist on, and a delivery test checklist.
* **Makers** enter their clay analysis and firing plan. They get predicted strength, water absorption and efflorescence risk, plus a firing window.
* **Quick check** estimates the strength band of a delivery from weight, size and a 24-hour soak, without a crushing machine.

> The data in this folder is **synthetic**. It was generated from Indian Standard limits and ceramic relationships, so it is fine for building and testing the method. Replace it with real lab and literature data before giving real advice.

---

## What is in the folder

```
brickadvisor/
  run_all.py                 runs steps 1-3 in one go
  requirements.txt           the Python libraries the project needs
  src/generate_data.py       STEP 1  makes the sample dataset
  src/eda.py                 STEP 2  cleans the data, calculates ceramic properties, makes charts and tables
  src/train_models.py        STEP 3  trains and tests the models, applies the quality gate
  src/metrics.py             the ceramic formulas (porosity, density, absorption, strength, ...)
  app/streamlit_app.py       STEP 4  the BrickAdvisor website
  data/                      plants.csv, brick_tests.csv (raw), brick_dataset_clean.csv, rules.csv, brick_library.csv
  figures/                   18 charts made by steps 2 and 3
  reports/                   EDA_REPORT.md, eda_tables.xlsx, cleaning_log.csv
  models/                    the trained models and model_card.json (accuracy and quality gate)
  notebooks/BrickAdvisor_Colab.ipynb   steps 1-3 in Google Colab, no installation
```

Everything has already been run once, so the website works straight away. Run the steps again whenever you change the data.

---

## Option A: put the website online. Browser only, nothing to install (easiest)

1. Unzip `brickadvisor.zip` on your computer.
2. Go to **github.com**, sign in, and click **+ → New repository**. Name it `brickadvisor`, choose **Public**, and click **Create repository**.
3. On the new repository page, click **uploading an existing file**. Open the unzipped `brickadvisor` folder, select **everything inside it** (all folders and files), and drag it into the browser. Click **Commit changes**.
   * Check that the `.streamlit` folder was uploaded too. It is hidden on some computers; if it's missing, that's fine, because it only sets the colours.
4. Go to **share.streamlit.io**, click **Continue with GitHub**, and allow access.
5. Click **Create app → Deploy a public app from GitHub**, and fill in:
   * Repository: `your-username/brickadvisor`
   * Branch: `main`
   * Main file path: `app/streamlit_app.py`
6. Click **Deploy**. After 2–3 minutes you get a link like `https://brickadvisor-yourname.streamlit.app` to share with anyone.

If your models were saved with a different library version, the site retrains them itself on its first start. That takes about a minute.

---

## Option B: run everything on your laptop

### Windows
1. Install Python from **python.org/downloads** (version 3.11 or 3.12).
   **On the first installer screen, tick "Add python.exe to PATH"**, then click Install Now.
2. Unzip `brickadvisor.zip`, for example into `Documents`.
3. Open the `brickadvisor` folder. Click the address bar at the top of the window, type `cmd`, and press **Enter**. A black Command Prompt window opens, already inside the folder.
4. Type each line below and press **Enter** after each one. Wait for each line to finish before typing the next.

```
pip install -r requirements.txt
python run_all.py
streamlit run app/streamlit_app.py
```

5. Your browser opens BrickAdvisor at `http://localhost:8501`. To stop the website, go back to the black window and press **Ctrl + C**.

### Mac
Same steps, but open **Terminal**, type `cd ` (with a space), drag the `brickadvisor` folder into the Terminal window, and press Enter. Then use `pip3` and `python3`:

```
pip3 install -r requirements.txt
python3 run_all.py
streamlit run app/streamlit_app.py
```

### Common problems
| Message | Fix |
| --- | --- |
| `'python' is not recognized` | Python wasn't added to PATH. Reinstall it and tick "Add python.exe to PATH". |
| `'streamlit' is not recognized` | Type `python -m streamlit run app/streamlit_app.py` instead. |
| `No module named ...` | Run `pip install -r requirements.txt` again. |
| The browser doesn't open | Open `http://localhost:8501` yourself. |

---

## Option C: steps 1–3 in Google Colab (no installation)

1. Open **colab.research.google.com**, then **File → Upload notebook**, and pick `notebooks/BrickAdvisor_Colab.ipynb`.
2. Click **Runtime → Run all**. When asked, upload `brickadvisor.zip`.
3. The charts, tables and model scores appear in the notebook. The last cell downloads the results.

---

## Using your own data later

1. Put real test results in `data/brick_tests.csv`, using the same column names as the sample, and each plant's clay analysis in `data/plants.csv`.
2. Don't run `generate_data.py` again, because it would overwrite your data. Run `python src/eda.py` and then `python src/train_models.py`.
3. Check `models/model_card.json`. The website only uses a model whose `gate_passed` is `true`.

## The selection rules
`data/rules.csv` holds the rules the website uses for each use: minimum strength, maximum absorption and efflorescence, and the allowed brick families. You can edit it in Excel. The load-bearing rows are **defaults that must be confirmed with your supervisor** and by IS 1905 design.
