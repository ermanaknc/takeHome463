# CENG 463 – Machine Learning Take-Home Midterm

Code, results and report of the CENG 463 take-home midterm.
This repository contains the final version of the code, results and report.

Datasets:
- Bank Marketing, UCI Machine Learning Repository (<https://archive.ics.uci.edu/dataset/222/bank+marketing>):
  classification (Q1, Q2, Q4, Q5)
- Ames Housing, De Cock (2011), Journal of Statistics Education 19(3) (<https://jse.amstat.org/v19n3/decock.pdf>):
  regression (Q3)

## Structure

```
notebooks/                 notebooks, run in numerical order
src/preprocessing.py       Bank Marketing: data loading, fixed split, preprocessing pipeline
src/ames.py                Ames Housing: data loading, fixed split, preprocessing pipeline
src/candidates.py          Q5: the five frozen candidates and the other finalised models (selected settings of Q2/Q4)
src/make_report_tables.py  exports the numbers and tables used in the report
data/raw/                  dataset files
outputs/splits.json        fixed train / validation / test row indices (Bank Marketing)
outputs/splits_ames.json   fixed train / validation / test row indices (Ames Housing)
outputs/tables/            result tables (CSV)
outputs/figures/           figures (PNG)
report/main.tex            report source
report/main.pdf            compiled report
```

| Notebook | Content |
|---|---|
| `00_download_data.ipynb` | Download the dataset |
| `01_Q1a_data_audit.ipynb` | Q1(a) Data audit |
| `02_Q1b_data_split.ipynb` | Q1(b) Data partitioning |
| `03_Q1c_preprocessing.ipynb` | Q1(c) Preprocessing pipeline |
| `04_Q1d_leakage_demo.ipynb` | Q1(d) Leakage demonstration |
| `05_Q2ab_tuning.ipynb` | Q2(a–b) Classifiers and hyperparameter tuning |
| `06_Q2cd_evaluation.ipynb` | Q2(c–d) Validation evaluation and class imbalance |
| `07_Q2e_error_analysis.ipynb` | Q2(e) Error analysis |
| `08_Q3a_audit_split.ipynb` | Q3(a) Ames data audit and partitioning |
| `09_Q3bcd_models.ipynb` | Q3(b–d) Regression models, complexity curves, regularisation |
| `10_Q3e_evaluation.ipynb` | Q3(e) Validation evaluation and residual analysis |
| `11_Q3_test_evaluation.ipynb` | Q3 One final evaluation of all finalized candidates on the test partition |
| `12_Q4ab_decision_tree.ipynb` | Q4(a–b) Single decision tree: Gini vs. entropy, complexity controls, small tree |
| `13_Q4cd_ensembles.ipynb` | Q4(c–d) Random Forest, AdaBoost, Gradient Boosting |
| `14_Q4e_comparison.ipynb` | Q4(e) Validation comparison, timing and feature importance |
| `15_Q5a_cv_comparison.ipynb` | Q5(a) Cross-validation comparison of the five candidates |
| `16_Q5b_robustness.ipynb` | Q5(b) Robustness to missing feature values on the validation partition |
| `17_Q5c_bootstrap.ipynb` | Q5(c) Paired bootstrap interval of a model difference |
| `18_Q5d_multicriteria.ipynb` | Q5(d) Multi-criteria selection table and weight sensitivity |
| `19_Q5e_test_evaluation.ipynb` | Q5(e) One final evaluation of all frozen candidates on the Bank test partition |

## Reproduction

Python 3.13; LaTeX with `latexmk` for the report. All random operations use seed 42.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

for nb in notebooks/*.ipynb; do
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace "$nb"
done

.venv/bin/python src/make_report_tables.py
cd report && latexmk main.tex
```

Environment used: Apple M4, 16 GB RAM, macOS 27.0.1, Python 3.13.5 (library versions in `requirements.txt`).
