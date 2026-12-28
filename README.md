# Week 4 – Decision Tree Mini-Lab & Regression Metrics

## Project Overview

This project focuses on implementing and evaluating Decision Tree Classification using Python and Scikit-learn. It also includes regression metric calculations and boundary testing to check how the program handles different types of input.

## Objectives

- Load and explore the Wine dataset.
- Compare decision trees with different maximum depths.
- Compare shallow and unrestricted decision trees.
- Perform hyperparameter tuning.
- Evaluate the selected model using a separate test dataset.
- Generate a confusion matrix and decision tree visualization.
- Calculate regression metrics.
- Perform boundary testing.

## Technologies Used

- Python
- NumPy
- Scikit-learn
- Matplotlib

## Dataset

**Dataset:** Wine Dataset

**Source:** Built-in Scikit-learn dataset (`sklearn.datasets.load_wine`).

Dataset details:
- Total samples: 178
- Number of features: 13
- Number of classes: 3

The dataset was divided into:
- Training samples: 106
- Development samples: 36
- Testing samples: 36

A stratified split was used to maintain class proportions across the datasets.

## Implementation

### 1. Decision Tree Classification

The Wine dataset was used to train and evaluate Decision Tree Classifiers.

Different tree depths (1, 3 and 5) were compared using 5-fold cross-validation.

Shallow and unrestricted trees were also evaluated to understand their training and development performance.

### 2. Hyperparameter Tuning

The following parameters were tested:

- `max_depth`: 1, 2, 3, 4, 5 and None
- `min_samples_leaf`: 1, 2, 4 and 6

The selected configuration was:

- Maximum depth: 5
- Minimum samples per leaf: 1
- Best CV Macro F1: 0.861

### 3. Model Evaluation

The selected model was evaluated using the held-out test dataset.

| Metric | Result |
|---|---:|
| Test Accuracy | 88.89% |
| Test Macro F1 | 89.48% |
| Development Accuracy | 91.67% |
| Development Macro F1 | 92.30% |

A confusion matrix and classification report were generated to examine the model's performance across the three classes.

### 4. Regression Metrics

The regression metrics implemented are:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

Results:

| Metric | Value |
|---|---:|
| MAE | 10.0000 |
| MSE | 100.0000 |
| RMSE | 10.0000 |
| R² | 0.9800 |

### 5. Boundary Testing

Seven boundary tests were performed:

1. Empty input
2. Single value
3. Zero values
4. Negative values
5. Duplicate values
6. Mismatched input lengths
7. NaN values

**Result: All 7 boundary tests passed.**

## Project Structure

```text
Week-4/
│
├── decision_tree.py
├── regression_metrics.py
├── boundary_tests.py
├── walkthrough.py
├── README.md
├── requirements.txt
│
└── Outputs/
    ├── decision_tree_results.txt
    ├── regression_results.txt
    ├── boundary_test_results.txt
    ├── confusion_matrix.png
    └── decision_tree.png
```

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Run

Run the decision tree program:

```bash
python decision_tree.py
```

Run the regression metrics program:

```bash
python regression_metrics.py
```

Run the boundary tests:

```bash
python boundary_tests.py
```

Run the walkthrough:

```bash
python walkthrough.py
```

## Output Files

All generated results and visualizations are stored in the `Outputs` folder.

- `decision_tree_results.txt` – Decision tree evaluation results.
- `regression_results.txt` – Regression metric results.
- `boundary_test_results.txt` – Boundary testing results.
- `confusion_matrix.png` – Confusion matrix visualization.
- `decision_tree.png` – Decision tree visualization.

## Key Observations

- Increasing tree depth improved cross-validation accuracy compared with a shallow tree.
- The unrestricted tree achieved 100% training accuracy.
- The selected decision tree achieved 88.89% accuracy on the test dataset.
- All seven boundary tests passed.
- Regression metrics provided a way to measure prediction errors.

## Conclusion

This mini-lab provided practical experience with Decision Tree Classification, cross-validation, hyperparameter tuning and model evaluation. Regression metrics and boundary testing were also implemented to understand prediction errors and verify program behavior.