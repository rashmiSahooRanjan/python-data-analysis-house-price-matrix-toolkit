**Project Title**: Slab1 Python Project

**Project Overview**

- **Description**: This repository contains three small Python modules that demonstrate data analysis, a simple house price prediction workflow, and matrix utilities. The project is organized for clarity so each module can be run independently and its outputs inspected in the `output` folders.
- **Languages/Tools**: Python 3.8+; common libraries listed in `requirements.txt`.

**Repository Structure**

- **Root**: project metadata and `requirements.txt`.
- **module1_data_analysis/**: simple data analysis and charts.
- **module2_house_price_prediction/**: example regression pipeline for house prices.
- **module3_matrix_operations/**: matrix utilities and tools.

Full tree (important files):

- [module1_data_analysis](module1_data_analysis/): contains `analysis.py`, dataset and charts output
- [module2_house_price_prediction](module2_house_price_prediction/): contains `house_price_prediction.py`, `model/` and `output/`
- [module3_matrix_operations](module3_matrix_operations/): contains `matrix_tool.py`

**Setup**

- **Prerequisites**: Python 3.8 or newer installed and available on `PATH`.
- **Create and activate virtual environment (Windows)**:

```powershell
py -3.10 -m venv venv
.\.venv\Scripts\Activate.ps1    # in PowerShell
```

- **Install dependencies**:

```powershell
pip install -r requirements.txt
```

If you prefer `venv` on other platforms, adapt activation accordingly (`source .venv/bin/activate`).

**How to Run Each Module**

- **Module 1 — Data Analysis**

  - Command: `python module1_data_analysis/analysis.py`
  - Input data: `module1_data_analysis/data/iris_dataset.csv`
  - Outputs: generated charts in `module1_data_analysis/output/charts/`
- **Module 2 — House Price Prediction**

  - Command: `python module2_house_price_prediction/house_price_prediction.py`
  - Input data: `module2_house_price_prediction/data/house_prices.csv`
  - Outputs: trained model in `module2_house_price_prediction/model/` and results in `module2_house_price_prediction/output/`
- **Module 3 — Matrix Operations**

  - Command: `python module3_matrix_operations/matrix_tool.py`
  - Behavior: provides example matrix computations and small CLI/demo outputs; results written to console or to files in `module3_matrix_operations/` if implemented.

**Expected Project Outputs**

- Each module writes outputs into its `output/` folder. Example file paths:
  - `module1_data_analysis/output/charts/output_plot.png` (example chart)
  - `module2_house_price_prediction/output/predictions.csv` (predicted values)
  - `module2_house_price_prediction/model/model.pkl` (saved model)

To include project output images in this document, reference any existing PNG in `module1_data_analysis/output/charts/`.

Example images already present:

![Scatter Plot](module1_data_analysis/output/charts/scatter_plot.png)

![Bar Chart](module1_data_analysis/output/charts/bar_chart.png)

![Correlation Heatmap](module1_data_analysis/output/charts/correlation_heatmap.png)

If you prefer a single image named `output_plot.png`, run `module1_data_analysis/analysis.py`, then copy or rename one of the generated charts to `module1_data_analysis/output/charts/output_plot.png`.

**Development Notes & Tips**

- Use the virtual environment to avoid dependency conflicts.
- If a script fails due to missing packages, double-check `requirements.txt` and run the install command again.
- For long-running training in `module2_house_price_prediction`, consider adding checkpointing in the script if not present.

**Troubleshooting**

- Common issues:
  - `ModuleNotFoundError`: ensure the virtual environment is active and `pip install -r requirements.txt` completed successfully.
  - FileNotFoundError: verify the CSV files exist under the `data/` subfolders.

**Contact & License**

- **Author**: Project owner (update this line with your name and contact information).
- **License**: Add or update a license file if you plan to redistribute this project.

---

## 👨‍💻 Authors

| Name                          | Role      |
| ----------------------------- | --------- |
| **Rashmi Ranjan Sahoo** | ML Developer |

If you'd like, I can also:

- Add a real sample output image into `module1_data_analysis/output/charts/` (you can upload one or let me generate a synthetic chart).
- Add `README.md` files into each module explaining module-specific details.
