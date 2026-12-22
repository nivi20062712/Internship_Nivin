# Task 02 | Train and compare models

## Run the notebook

1. Open [Google Colab](https://colab.research.google.com/) and upload Task02.ipynb.
2. Select Runtime → Run all. No CSV or API key is required.
3. Compare the scores and inspect the misclassified flowers below the table.

For local use, install Jupyter, NumPy and scikit-learn with `python -m pip install jupyter numpy scikit-learn`, then run `jupyter notebook Task02.ipynb`.

## Design

The [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) comes bundled with scikit-learn. All models share Task 01’s stratified 120/30 split with seed 42. Scaling is fitted only on training data for logistic regression and KNN. The depth-two tree uses raw measurements. Settings were fixed before comparison.

Macro F1 gives equal weight to each species and accounts for both missed flowers and false identifications.

| Model | Correct | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Decision tree | 28/30 | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| Logistic regression | 28/30 | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| KNN (k=5) | 28/30 | 0.9333 | 0.9444 | 0.9333 | 0.9327 |

All three got 28 of 30 correct. The tree and logistic regression tied on macro F1. Each confused one versicolor with virginica and one virginica with versicolor. KNN missed two virginica flowers, giving that species only 80% recall. This explains its slightly lower macro F1 despite identical accuracy.

The 0.0006 gap is too small to establish a reliable winner on 30 flowers. All models identified every setosa. For a simple explanation, the depth-two tree is a reasonable choice. For future tuning, use cross-validation on training rows and reserve fresh data for final evaluation because these test results have already been inspected.