# ==========================================================
# PROJECT 2: DATA CLASSIFICATION USING KNN (IRIS DATASET)
# ==========================================================

# ==================== IMPORT LIBRARIES ====================

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ==================== 1. LOAD DATASET ====================

print("=" * 60)
print("IRIS FLOWER CLASSIFICATION USING KNN")
print("=" * 60)

iris = load_iris()

X = iris.data
y = iris.target

print("\nDataset Loaded Successfully!")

print("\nDataset Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

print("\nClass Names:")
print(iris.target_names)

# Convert dataset into DataFrame

df = pd.DataFrame(
    X,
    columns=iris.feature_names
)

print("\nFirst 5 Records:")
print(df.head())


# ==================== 2. FEATURE SCALING ====================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Data Scaling Completed!")


# ==================== 3. TRAIN TEST SPLIT ====================

print("\nSplitting Dataset into Training and Testing Sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=42,
    shuffle=True
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))


# ==================== 4. CREATE KNN MODEL ====================

print("\nCreating KNN Model...")

model = KNeighborsClassifier(
    n_neighbors=5
)

# ==================== 5. TRAIN MODEL ====================

print("Training Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")


# ==================== 6. MAKE PREDICTIONS ====================

print("\nMaking Predictions...")

predictions = model.predict(X_test)

print("Prediction Completed!")


# ==================== 7. EVALUATION ====================

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions,
    average="weighted"
)

recall = recall_score(
    y_test,
    predictions,
    average="weighted"
)

f1 = f1_score(
    y_test,
    predictions,
    average="weighted"
)

cm = confusion_matrix(
    y_test,
    predictions
)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print("Accuracy  :", round(accuracy, 4))
print("Precision :", round(precision, 4))
print("Recall    :", round(recall, 4))
print("F1 Score  :", round(f1, 4))


# ==================== 8. CONFUSION MATRIX ====================

print("\nConfusion Matrix:")
print(cm)


# ==================== 9. CLASSIFICATION REPORT ====================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    )
)


# ==================== 10. CONFUSION MATRIX HEATMAP ====================

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.show()


# ==================== 11. ELBOW METHOD ====================

print("\nFinding Optimal K Value...")

accuracy_scores = []

k_values = range(1, 31)

for k in k_values:

    knn = KNeighborsClassifier(
        n_neighbors=k
    )

    knn.fit(X_train, y_train)

    score = knn.score(
        X_test,
        y_test
    )

    accuracy_scores.append(score)


# ==================== 12. BEST K VALUE ====================

optimal_k = k_values[
    np.argmax(accuracy_scores)
]

print("\nOptimal K Value =", optimal_k)


# ==================== 13. ELBOW CURVE ====================

plt.figure(figsize=(10, 6))

plt.plot(
    k_values,
    accuracy_scores,
    marker="o",
    linewidth=2
)

plt.xlabel("K Value")
plt.ylabel("Accuracy")
plt.title("Elbow Method - Optimal K")

plt.grid(True)

plt.axvline(
    x=optimal_k,
    color="red",
    linestyle="--",
    label=f"Best K = {optimal_k}"
)

plt.legend()

plt.show()


# ==================== 14. FINAL MESSAGE ====================

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)
