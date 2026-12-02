"""
Runs the whole project in order:
  Step 1  make the sample dataset        (src/generate_data.py)
  Step 2  clean it and do the EDA        (src/eda.py)
  Step 3  train and test the models      (src/train_models.py)

Run it with:   python run_all.py
Then start the website with:   streamlit run app/streamlit_app.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
steps = [("Step 1 of 3: making the sample dataset", "generate_data.py"),
         ("Step 2 of 3: cleaning the data and running the EDA", "eda.py"),
         ("Step 3 of 3: training and testing the models", "train_models.py")]
for title, script in steps:
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)
    result = subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT)
    if result.returncode != 0:
        print(f"\nSomething went wrong in {script}. Read the red error message above.")
        sys.exit(1)
print("\nAll done! Look in the figures/ and reports/ folders.")
print("Now start the website with:   streamlit run app/streamlit_app.py")
