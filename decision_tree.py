
# decision_tree.py

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV
)
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score
)

# --------------------------------------------------
# 1. Load Wine Dataset
# --------------------------------------------------

wine = load_wine()

X = wine.data
y = wine.target

print("WINE DATASET")
print("Total Samples:", len(X))
print("Number of Features:", X.shape[1])
print("Classes:", wine.target_names)


# --------------------------------------------------
# 2. Stratified Train / Development / Test Split
# --------------------------------------------------

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_dev, y_train, y_dev = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\nDATA SPLIT")
print("Training Samples:", len(X_train))
print("Development Samples:", len(X_dev))
print("Testing Samples:", len(X_test))


# --------------------------------------------------
# 3. Compare Depths 1, 3 and 5 Using Training Folds
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nDEPTH COMPARISON (5-FOLD CROSS VALIDATION)")

for depth in [1, 3, 5]:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    print(
        f"Depth {depth}: "
        f"Fold Scores = {np.round(scores, 4)}, "
        f"Mean Accuracy = {scores.mean():.4f}"
    )


# --------------------------------------------------
# 4. Shallow and Unrestricted Tree Comparison
# --------------------------------------------------

shallow_tree = DecisionTreeClassifier(
    max_depth=1,
    random_state=42
)

unrestricted_tree = DecisionTreeClassifier(
    max_depth=None,
    random_state=42
)

shallow_tree.fit(X_train, y_train)
unrestricted_tree.fit(X_train, y_train)

print("\nSHALLOW VS UNRESTRICTED TREE")

for name, model in [
    ("Shallow Tree", shallow_tree),
    ("Unrestricted Tree", unrestricted_tree)
]:

    train_predictions = model.predict(X_train)
    dev_predictions = model.predict(X_dev)

    print(f"\n{name}")
    print(
        "Training Accuracy:",
        round(accuracy_score(y_train, train_predictions), 4)
    )
    print(
        "Development Accuracy:",
        round(accuracy_score(y_dev, dev_predictions), 4)
    )


# --------------------------------------------------
# 5. Hyperparameter Tuning
# --------------------------------------------------

parameter_grid = {
    "max_depth": [1, 2, 3, 4, 5, None],
    "min_samples_leaf": [1, 2, 4, 6]
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    parameter_grid,
    cv=cv,
    scoring="f1_macro",
    return_train_score=True,
    n_jobs=1
)

grid_search.fit(X_train, y_train)

print("\nHYPERPARAMETER RESULTS")

for i, params in enumerate(grid_search.cv_results_["params"]):
    print(
        params,
        "CV Macro F1:",
        round(grid_search.cv_results_["mean_test_score"][i], 4)
    )

print("\nSELECTED CONFIGURATION")
print(grid_search.best_params_)
print("Best CV Macro F1:", round(grid_search.best_score_, 4))


# --------------------------------------------------
# 6. Development Evaluation
# --------------------------------------------------

best_model = grid_search.best_estimator_

dev_predictions = best_model.predict(X_dev)

print("\nDEVELOPMENT RESULTS")
print(
    "Development Accuracy:",
    round(accuracy_score(y_dev, dev_predictions), 4)
)

print(
    "Development Macro F1:",
    round(f1_score(y_dev, dev_predictions, average="macro"), 4)
)


# --------------------------------------------------
# 7. Final Held-Out Test Evaluation
# --------------------------------------------------

test_predictions = best_model.predict(X_test)

print("\nFINAL TEST RESULTS")

print(
    "Test Accuracy:",
    round(accuracy_score(y_test, test_predictions), 4)
)

print(
    "Test Macro F1:",
    round(f1_score(y_test, test_predictions, average="macro"), 4)
)


# --------------------------------------------------
# 8. Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1, 2]
)

print("\nCONFUSION MATRIX")
print("Class order:", wine.target_names)
print(cm)

plt.figure(figsize=(7, 5))

plt.imshow(cm, cmap="Blues")
plt.title("Wine Classification Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks(range(3), wine.target_names, rotation=20)
plt.yticks(range(3), wine.target_names)

for i in range(3):
    for j in range(3):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()


# --------------------------------------------------
# 9. Per-Class Classification Scores
# --------------------------------------------------

print("\nPER-CLASS CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        test_predictions,
        target_names=wine.target_names,
        zero_division=0
    )
)


# --------------------------------------------------
# 10. Explain One Classification Error
# --------------------------------------------------

misclassified = np.where(test_predictions != y_test)[0]

print("\nMISCLASSIFICATION ANALYSIS")

if len(misclassified) > 0:

    index = misclassified[0]

    actual = y_test[index]
    predicted = test_predictions[index]

    print("Test Sample Index:", index)
    print("Actual Class:", wine.target_names[actual])
    print("Predicted Class:", wine.target_names[predicted])

    print(
        "Observation: The model assigned this sample to a different "
        "wine class. This indicates that the selected feature values "
        "overlap with patterns learned for another class."
    )

else:
    print("No misclassified samples in the test set.")


# --------------------------------------------------
# 11. Decision Tree Visualization
# --------------------------------------------------

plt.figure(figsize=(18, 10))

plot_tree(
    best_model,
    feature_names=wine.feature_names,
    class_names=wine.target_names,
    filled=True,
    rounded=True,
    fontsize=7
)

plt.title("Selected Decision Tree Model")
plt.tight_layout()
plt.savefig("decision_tree.png")
plt.close()

print("\nGenerated confusion_matrix.png")
print("Generated decision_tree.png")
print("\nDecision Tree Mini-Lab Completed Successfully.")
