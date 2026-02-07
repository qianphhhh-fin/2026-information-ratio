# Alpha 101 Resurrection Project

This project implements a framework for identifying "Hidden Alphas" (nonlinear factors) using Information Theory and "resurrecting" them via nonlinear transformations.

## 📂 Project Structure

*   `alpha101_lib.py`: Core implementation of WorldQuant Alpha 101 formulas.
*   `alpha101_data.csv`: Source data (Prices, Volume, VWAP).
*   `nlin_trans.py`: Library of 15+ nonlinear transformation functions.
*   `2_screen_backtest.py`: Main execution script for Screening (T1) and Resurrection (T2).
*   `2_screening.py`, `2_nonlinear.py`, `2_backtest.py`: Preliminary analysis scripts.
*   `result/`: Directory containing generated plots, tables, and logs.
*   `tex/`: LaTeX source for the research paper (`ir.tex`).
*   `tests/`: Unit tests.

## 🚀 Reproduction Steps

### 1. Environment Setup
Ensure you have Python 3.8+ installed with the following dependencies:
```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn pytest
```

### 2. Data Preparation
The `alpha101_data.csv` file should be present in the root directory.

### 3. Run Unit Tests
Verify the integrity of the transformation library:
```bash
pytest tests/test_nlin_trans.py
```

### 4. Execute Factor Resurrection
Run the main script to screen for "dead" factors and attempt resurrection:
```bash
python 2_screen_backtest.py
```
This will generate:
*   `result/resurrection_details.csv`: Detailed metrics.
*   `result/heatmap_Delta_Sharpe.png`: Visualization of improvements.
*   `result/best_transforms.tex`: LaTeX table of best transformations.

### 5. Compile Research Paper
To generate the final PDF report:
```bash
cd tex
latexmk -pdf ir.tex
```
The output `ir.pdf` will be created in the `tex/` directory.

## 📊 Key Findings
*   Linear metrics (IC) often miss valuable signals.
*   Information Sharpe Ratio (ISR) effectively identifies potential in low-IC factors.
*   Simple nonlinear transforms (Rank, Z-Score) can significantly boost the performance of "Hidden Alphas".
