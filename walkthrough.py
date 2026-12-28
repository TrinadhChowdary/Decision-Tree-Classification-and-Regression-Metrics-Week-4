
# walkthrough.py
# Decision Tree Classification - Iris Dataset
# Reproduction of the Hands-On Code Walkthrough

import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------
# 1. Load Dataset
# ---------------------------------------

iris = load_iris()

X = iris.data
y = iris.target

print("IRIS DATASET")
print("Total Samples:", len(X))
print("Features:", iris.feature_names)
print("Classes:", iris.target_names)


# ---------------------------------------
# 2. Split Dataset
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nDATASET SPLIT")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ---------------------------------------
# 3. Hyperparameter Tuning
# ---------------------------------------

parameter_grid = {
    "max_depth": [1, 2, 3, 5]
}

search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    parameter_grid,
    cv=5,
    scoring="f1_macro"
)

search.fit(X_train, y_train)

print("\nBEST PARAMETERS")
print("Best parameters:", search.best_params_)
print("Best CV Macro F1:", round(search.best_score_, 4))


# ---------------------------------------
# 4. Final Prediction
# ---------------------------------------

best_model = search.best_estimator_

predictions = best_model.predict(X_test)


# ---------------------------------------
# 5. Model Evaluation
# ---------------------------------------

accuracy = accuracy_score(y_test, predictions)

print("\nMODEL EVALUATION")
print("Accuracy:", round(accuracy, 4))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        predictions,
        target_names=iris.target_names,
        zero_division=0
    )
)


# ---------------------------------------
# 6. Decision Tree Visualization
# ---------------------------------------

plt.figure(figsize=(14, 8))

plot_tree(
    best_model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True
)

plt.title("Decision Tree - Iris Dataset")
plt.tight_layout()

plt.savefig("walkthrough_tree.png")
plt.close()

print("\nDecision Tree visualization saved.")
print("Walkthrough completed successfully.")
