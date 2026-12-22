# Task 03 | Iris feature engineering and tuning

## Run

1. Upload Task03.ipynb to [Google Colab](https://colab.research.google.com/).
2. Select Runtime → Run all. No external data files are needed.
3. Review the fold scores and the five repetition averages.

For a local run, install dependencies with `python -m pip install numpy scikit-learn jupyter` and launch `jupyter notebook Task03.ipynb`.

## Design

Use the [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) bundled with scikit-learn. Preserve Task 02's stratified split (seed 42) and use only the 120 training examples. Add petal length × petal width and petal length / sepal length. Compare three logistic regression pipelines on identical repeated five-fold splits. Fit scaling within each fold. Four-fold inner grid search compares C values 0.1, 1, 10 and 100. Macro F1 gives equal weight to each species.

## Findings

| Logistic regression | Mean macro F1 |
|---|---:|
| Original four features, C = 1 | 95.80% |
| Six features, C = 1 | 96.13% |
| Six features, C selected by inner folds | 95.95% |

The first five folds tied. To check sensitivity to the split, the experiment was extended to five repetitions, including that first run. The extra features improved the mean by 0.33 percentage points. Tuning finished 0.15 points above the original but below the fixed six-feature model.

For this dataset, keep the six features with C = 1 as the simplest leading option. The differences are small and the 25 scores share data. These exploratory results do not establish a reliable advantage on new flowers. Task 02 used a different evaluation method, so its test score is not the baseline here.