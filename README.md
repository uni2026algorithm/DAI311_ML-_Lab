# Formula 1 Podium Predictor

This project uses Formula 1 race data to predict whether a driver will finish on the podium (top three). It collects race results from 2020-2025, performs exploratory data analysis, trains several binary classification models, and ranks drivers for a 2026 qualifying result.

The project is implemented in [`ML_Project.ipynb`](ML_Project.ipynb).

## Authors

- Ghala Sarram - 2231154293
- Kowsar Mohammad - 2231164859

## Project Overview

The machine learning task is binary classification:

- `Podium = 1`: the driver finished in position 1, 2, or 3
- `Podium = 0`: the driver finished outside the top three

The notebook uses `Year`, `Driver`, `Team`, and `Grid` as features. `Grid` is the driver's starting position, while `Position` is used only to create the target label and is excluded from model training to prevent data leakage.

## Project Workflow

### 1. Data collection

The notebook downloads Formula 1 results from the Jolpi Ergast-compatible API:

```text
https://api.jolpi.ca/ergast/f1/{year}/results/?limit=1000
```

It requests seasons from 2020 through 2025 and extracts:

- Year
- Race
- Driver
- Team
- Grid position
- Final position
- Points
- Completed laps

The collected snapshot contains 600 result rows: 100 rows for each of the 2020-2025 seasons.

### 2. Data preparation

- Converts `Grid`, `Position`, `Points`, and `Laps` from strings to numeric values.
- Checks for missing values and duplicate rows.
- Creates the binary `Podium` target from `Position`.
- Retains the result and race columns for analysis but excludes the final position and post-race metrics from prediction features.

The snapshot has no missing values or duplicate rows.

### 3. Exploratory data analysis

The notebook explores:

- The distribution of podium versus non-podium results
- Drivers with the most podium finishes
- Teams with the most podium finishes
- Podium rates at each starting grid position
- Podium totals by season
- Race and season coverage

The target distribution is imbalanced:

| Result | Rows | Percentage |
|---|---:|---:|
| Non-podium (`0`) | 509 | 84.83% |
| Podium (`1`) | 91 | 15.17% |

Starting-grid position is strongly associated with podium success. In the collected snapshot, 90% of grid-position-1 starts, 66.67% of grid-position-2 starts, and 63.33% of grid-position-3 starts resulted in a podium.

The most successful drivers and teams in the snapshot are:

- **Most podiums:** Max Verstappen - 24
- **Most podiums by team:** Red Bull - 34
- Other leading teams include Mercedes, Ferrari, McLaren, and Aston Martin.

### 4. Feature selection and encoding

The model feature matrix is:

```text
Year, Driver, Team, Grid
```

The notebook processes features with a scikit-learn `ColumnTransformer`:

- Standard scaling: `Year`, `Grid`
- One-hot encoding: `Driver`, `Team`
- Unknown categories: ignored during test or future prediction

This produces 51 processed features.

### 5. Race-aware train/test split

Rows are grouped by season and race name. `GroupShuffleSplit` assigns complete races to the train or test set, rather than splitting individual drivers from the same race across both sets.

- Training rows: 460
- Test rows: 140
- Split ratio: 80% training / 20% testing
- Random seed: 42

This grouping reduces the risk of records from the same race leaking across the train/test boundary.

### 6. Model training

The notebook trains and compares three classifiers:

1. Logistic Regression
   - Balanced class weights
   - 1,000 maximum iterations
   - Random seed 42
2. Decision Tree
   - Maximum depth of 4
   - Random seed 42
3. Random Forest
   - 200 estimators
   - Random seed 42

## Evaluation Findings

The models are evaluated with accuracy, precision, recall, F1-score, and confusion matrices on the held-out race-group test set.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 86.43% | 52.78% | 90.48% | 66.67% |
| Decision Tree | 91.43% | 65.52% | 90.48% | 76.00% |
| Random Forest | **92.86%** | **76.19%** | **76.19%** | **76.19%** |

The test set contains 140 rows and 21 actual podium results.

### Confusion matrices

| Model | True non-podium | False podium | False non-podium | True podium |
|---|---:|---:|---:|---:|
| Logistic Regression | 102 | 17 | 2 | 19 |
| Decision Tree | 109 | 10 | 2 | 19 |
| Random Forest | 114 | 5 | 5 | 16 |

The Random Forest has the highest accuracy and the fewest false podium predictions. It is therefore the selected final model.

A notable trade-off is that Logistic Regression and the Decision Tree recall more podium cases (90.48%), while the Random Forest provides better precision and overall balance (76.19% precision and recall).

## 2026 Podium Prediction

The notebook can request qualifying results for a 2026 race round and use the trained Random Forest to rank the drivers. In the saved prediction section, round 5 is queried and the model produced:

| Predicted position | Driver | Team | Grid | Podium probability |
|---:|---|---|---:|---:|
| 1st | Norris | McLaren | 3 | 97.46% |
| 2nd | Russell | Mercedes | 1 | 78.00% |
| 3rd | Antonelli | Mercedes | 2 | 54.50% |

This is an illustrative notebook output because the prediction endpoint depends on live 2026 qualifying data.

## Setup

### Prerequisites

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab
- Internet access for the Ergast-compatible API

### Install dependencies

Create and activate a virtual environment, then install the required packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyter pandas numpy matplotlib seaborn requests scikit-learn
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

### Run the notebook

```bash
jupyter notebook ML_Project.ipynb
```

Run all cells from the beginning. The first section requires network access because it downloads race results.

## Reproducing the Results

1. Run the imports and data collection cells.
2. Execute the data preparation and EDA cells.
3. Run the race-aware split and preprocessing cells.
4. Train all three models.
5. Compare the evaluation table and confusion matrices.
6. Optionally run the 2026 qualifying-prediction section.

The stored 2020-2025 model outputs are reproducible when the API response is the same and the notebook's random states are unchanged. Live 2026 predictions may change as qualifying data becomes available or when the upstream API snapshot changes.

## Known Limitations

- The collected training snapshot is relatively small (600 rows).
- The data is heavily imbalanced toward non-podium finishes.
- The snapshot only includes the race count returned by the API for each requested season.
- Driver and team categories may be unknown to the encoder for future seasons.
- Grid position and season alone do not capture race pace, car setup, weather, incidents, pit strategy, penalties, or retirements.
- Model probabilities and rankings are predictions, not guarantees.
- Results should be interpreted as a held-out evaluation rather than a complete future-race forecast.
