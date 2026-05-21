# Minimal supervised-classification demo.
# Given 4 measurements of an iris flower, predict the species (setosa / versicolor / virginica).
# The flow below is the universal scikit-learn pattern: load -> split -> fit -> predict -> evaluate.

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


DATASET_DESCRIPTION = """\
=== The Iris Dataset ===
The "hello world" of machine learning. Collected by botanist Edgar Anderson
in 1935 and popularized by statistician R.A. Fisher in 1936.

  Samples : 150 flowers (50 per species — perfectly balanced)
  Features: 4 physical measurements per flower, all in centimeters
              - sepal length
              - sepal width
              - petal length
              - petal width
  Classes : 3 iris species
              - setosa     (linearly separable from the other two)
              - versicolor (overlaps with virginica on petal size)
              - virginica  (overlaps with versicolor on petal size)
  Task    : multi-class classification — predict the species from the 4 measurements
"""


def main():
    print(DATASET_DESCRIPTION)

    # Built-in dataset shipped with scikit-learn — no download needed.
    # X is a (150, 4) matrix of measurements. y is a length-150 array of labels (0, 1, 2).
    data = load_iris()
    X, y = data.data, data.target
    feature_names = data.feature_names
    class_names = data.target_names

    # Hold out 20% of the data as a test set the model never sees during training.
    # Without this split we can't tell learning apart from memorization.
    #   stratify=y       -> keeps the 3 classes balanced in both splits
    #   random_state=42  -> makes the split reproducible run-to-run
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Logistic Regression is a *classifier*, despite the historical name.
    # It learns a linear decision boundary between classes.
    # max_iter=200 just gives the optimizer enough steps to converge on this small dataset.
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)  # this single call is "the learning"

    # Ask the trained model for its guess on every test flower, then compare to the truth.
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Features: {feature_names}")
    print(f"Classes:  {list(class_names)}")
    print(f"Train size: {len(X_train)}   Test size: {len(X_test)}")
    print(f"Test accuracy: {accuracy:.2%}\n")

    # Per-class precision / recall / F1. Accuracy hides class-specific mistakes; this doesn't.
    #   precision = of the flowers we *called* X, how many actually were X
    #   recall    = of the *actual* X flowers, how many we caught
    #   f1        = a single number balancing the two
    print(classification_report(y_test, predictions, target_names=class_names))

    # Three brand-new, hand-picked measurements — the model has never seen these rows.
    # predict_proba returns confidence over every class, not just the winning label,
    # so we can show uncertainty as a first-class output.
    samples = np.array([
        [5.1, 3.5, 1.4, 0.2],
        [6.7, 3.0, 5.2, 2.3],
        [5.9, 3.0, 4.2, 1.5],
    ])
    probabilities = model.predict_proba(samples)
    labels = model.predict(samples)

    print("Live predictions:")
    for features, label, probs in zip(samples, labels, probabilities):
        confidence = probs.max()
        print(f"  {features} -> {class_names[label]} ({confidence:.1%})")


if __name__ == "__main__":
    main()
