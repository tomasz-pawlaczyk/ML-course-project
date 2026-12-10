# Wafer yield regression

This project predicts the proportion of functional dies on a wafer and compares how early the available measurements can support that prediction. The input is `data/semiconductor_yield_forecasting_data.csv`, from Ayyappan Marimuthu's [Semiconductor Yield dataset](https://www.kaggle.com/datasets/ayyappanmarimuthu/semiconductor-yield). It contains 1,250 wafers from 50 lots, with 25 wafers per lot. There are no missing values or duplicate rows. The model excludes `lot_id`, `wafer_id` and `process_date`.

## Run on Windows

Open PowerShell in the folder containing `data` and `PEOPLE_WORK_FOLDERS`. Select a Python 3.11 environment in VS Code. The following commands use the interpreter on that terminal's path. The experiments were verified with Python 3.11.9.

```powershell
python --version
python -m pip install -r .\PEOPLE_WORK_FOLDERS\INIGO\requirements.txt
python .\PEOPLE_WORK_FOLDERS\INIGO\01_load_data.py
python .\PEOPLE_WORK_FOLDERS\INIGO\explore_yield.py
python .\PEOPLE_WORK_FOLDERS\INIGO\04_final_evaluation.py
```

The first script verifies the saved assignments in `results/lot_splits.csv` against the original seed-42 split. Keep that CSV with the scripts. Exploration writes the development summary and figure. The final script runs the development comparisons, fits the selected model on all 40 development lots and evaluates it on the 10 held-out lots. It rebuilds the result tables from the data in the same run.

For development work, `02_compare_models.py` runs the numeric comparison, `03_compare_all_features.py` runs the mixed comparison, and `compare_stage_models.py` runs all three stages. Each can run independently with the saved split. Use the stage script to reproduce the comparisons without evaluating the held-out lots.

## Models and evaluation

- The original split applies `train_test_split` to sorted, unique lot IDs and shuffled `KFold` to the 40 development lot IDs, both with seed 42. Each of the four rounds trains on 30 lots and validates on 10. Every model uses the same saved folds.
- Ordinary least squares provides a linear reference. Ridge tests `alpha` values of 0.2, 1 and 10. Huber tests `epsilon` values of 1.35, 1.75 and 1.9 at `alpha=0`. Regression trees test depths of 3, 5 and 8. These comparisons assess shrinkage, sensitivity to large residuals and the value of more tree splits.
- The full comparison uses 18 numerical inputs, then adds six categorical inputs. Each fold fits its own pipeline. The linear models standardize numerical inputs. Trees keep their original units. The mixed pipelines one-hot encode the categorical inputs and handle previously unseen levels.
- Selection minimizes the mean of the four validation MSEs. A tie within `1e-12` favors fewer original predictors. The CSVs also report mean fold MAE, mean fold R² and `sqrt_mean_mse`, the square root of the mean fold MSE. All folds contain 250 wafers. Multiplying MAE or RMSE by 100 gives percentage points of yield.

## Results

The depth-3 tree tied across feature sets and was selected with the 18 numerical predictors. Mean validation MSE was **0.01026312** and mean validation R² was **0.64053**. On the 250 held-out wafers, RMSE was **11.35 percentage points**, MAE was **9.50 percentage points** and R² was **0.58886**. The first split was on `critical_dimension` at about **23.9992**. Its impurity importance was **0.822**, followed by `vth` at **0.088**. These values describe how this tree splits the development data. They do not measure causal effects.

| Available measurements | A: fixed depth-3 numeric tree, validation RMSE (pp) | B: lowest-MSE candidate, validation RMSE (pp) |
|---|---:|---|
| After processing | 17.70 | 12.48, Ridge (`alpha=10`), 9 numerical + 6 categorical |
| After inline measurements | 11.03 | 11.03, depth-3 tree, 15 numerical |
| After electrical measurements | 10.13 | 10.13, depth-3 tree, 18 numerical |

The reference that predicts the training mean in each fold gives **17.26 pp**. After processing, the tree reaches **12.60 pp** when it also receives the six categorical inputs. This helps explain the difference between A and B. B reports selection scores on the four development folds. Only the selected full-stage model has a held-out test score.

Stage inputs accumulate in `PRODUCTION_STAGES` in `wafer_yield.py`. The experiment assumes product, technology and tools are known after processing, defect measurements are available with inline metrology, and the electrical measurements precede the final yield. The dataset provides no per-measurement timestamps. Using these predictions in a fab would require confirming that timing and specifying the acceptable error.

## Saved outputs

| In `results/` | Contents |
|---|---|
| `lot_splits.csv` | Original lot assignments used by every script |
| `development_summary.csv`, `yield_exploration.png` | Descriptive statistics, yield distribution and critical-dimension plot for development |
| `model_comparison_numeric.csv`, `model_comparison_all_features.csv` | Ten full-stage configurations per feature set |
| `production_stages.csv` | Experiment A, the fixed tree refitted at each stage |
| `production_stage_comparison.csv`, `production_stages_best.csv` | All 60 stage candidates and the three selected rows with their baseline |
| `final_test.csv`, `feature_importance.csv`, `tree_rules.txt` | Held-out metrics, impurity importances and tree rules in original measurement units |

In the original archive, the full-stage numeric trees at depths 5 and 8 had mean MSEs of 0.01198426 and 0.01502580. This run gives 0.01194967 and 0.01499706. Replaying the original code in the verified environment reproduced the revised development MSEs for all 60 candidates. The archived and revised runs agree on the selected models, stage scores and held-out results at the precision reported above.
