# Comparative Regression Assignment

This project compares six machine learning regression algorithms using a small dataset provided in the assignment document.

## Algorithms Used

1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression
4. K-Nearest Neighbors (KNN)
5. Neural Network (MLP)
6. XGBoost Regression

## Dataset

The notebook uses the same sample dataset as `Comparative_Regression_Assignment_New.docx`.

| Row | Input (x) | Target (y) |
|---|---:|---:|
| 1 | 1.5 | 1.0 |
| 2 | 2.5 | 1.4 |
| 3 | 3.5 | 2.0 |
| 4 | 4.5 | 2.4 |
| 5 | 5.5 | 3.2 |
| Test | 4.0 | 2.2 (actual) |

There are five training examples and one separate test example.

**Important:** This is a small illustrative dataset for demonstrating the algorithms. It is not the full California Housing dataset.

## Project Files

- `Comparative_Regression_Assignment.ipynb` — Jupyter Notebook containing the code, with a separate section for each regression model.
- `Comparative_Regression_Assignment_New.docx` — Assignment report with handwritten examples and explanations.
- `README.md` — Project overview and instructions.

## Requirements

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib scikit-learn xgboost
```

## How to Run

### Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `Comparative_Regression_Assignment.ipynb`.
3. If XGBoost is not installed, run this in a notebook cell:

   ```python
   %pip install xgboost
   ```

4. Run the notebook cells from top to bottom.

### Jupyter Notebook

1. Install the required libraries.
2. Open a terminal in the project folder.
3. Start Jupyter:

   ```bash
   jupyter notebook
   ```

4. Open `Comparative_Regression_Assignment.ipynb`.
5. Run all cells in order.

## Evaluation

The notebook calculates these regression metrics:

- **MAE:** Mean Absolute Error
- **MSE:** Mean Squared Error
- **RMSE:** Root Mean Squared Error
- **R²:** Coefficient of Determination

Because the dataset contains only five training examples, the notebook uses **Leave-One-Out Cross-Validation (LOOCV)** for the training-set evaluation. Each row is predicted once while being left out of the training data.

The notebook also trains each model on all five training rows and predicts the separate test input, `x = 4.0`.

## Output Files

After running the notebook, it generates:

- `assignment_model_results.csv` — Comparison of model evaluation metrics and test predictions.
- `assignment_predictions.png` — Bar chart comparing model predictions for the test input.

## Notes

- Run the notebook from top to bottom so that the shared dataset and evaluation function are defined before the model sections.
- The Python model predictions may differ from the handwritten examples because the model configurations and training procedures are different.
- With only five training rows, evaluation scores are for classroom demonstration and should not be treated as reliable real-world performance estimates.
