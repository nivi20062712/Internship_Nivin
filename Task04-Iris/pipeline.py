"""Run from top to bottom with Python or Colab."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Load measurements in cm and reserve the same rows as Tasks 01–03.
iris = load_iris()
X, y, species = iris.data, iris.target, iris.target_names
train, test = train_test_split(np.arange(len(y)), test_size=0.2,
                               stratify=y, random_state=42)
assert not set(train).intersection(test)
print("Training and evaluation rows:", len(train), len(test))
print("Input order:", iris.feature_names)

# Build features inside the pipeline so new samples follow the same steps.
def add_features(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[1] != 4 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Supply four positive, finite measurements per row in cm.")
    petal_size = x[:, 2] * x[:, 3]
    relative_length = x[:, 2] / x[:, 0]
    return np.column_stack([x, petal_size, relative_length])

model = make_pipeline(FunctionTransformer(add_features), StandardScaler(),
                      LogisticRegression(C=1.0, max_iter=2000))
model.fit(X[train], y[train])

# Evaluate and inspect every error.
actual = y[test]
pred = model.predict(X[test])
print("Correct:", int((pred == actual).sum()), "/", len(test))
print(f"Accuracy {accuracy_score(actual, pred):.2%}")
print(f"Macro F1 {f1_score(actual, pred, average='macro'):.4f}")
print("Rows = actual, columns = predicted", species)
print(confusion_matrix(actual, pred, labels=[0, 1, 2]))
print("Source row (zero-based) | measurements | actual -> predicted | model scores")
for i in np.flatnonzero(pred != actual):
    row = test[i]
    scores = model.predict_proba(X[[row]])[0]
    print(row, X[row], species[actual[i]], "->", species[pred[i]], scores.round(3))
for label in [1, 2]:
    petals = X[train][y[train] == label, 2:]
    print(species[label], "training petal length and width min/max:",
          petals.min(axis=0), petals.max(axis=0))

# Edit this example to classify one flower.
sample = [[5.1, 3.5, 1.4, 0.2]]
print("Example prediction:", species[model.predict(sample)[0]])
