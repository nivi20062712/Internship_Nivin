# Task 04 | Predicting Iris species from four measurements

The model correctly identified **29 of 30 flowers** (96.67% accuracy, 0.9666 macro F1). Its one error was a close call between versicolor and virginica.

## Run in Google Colab

Upload Task04.ipynb to [Colab](https://colab.research.google.com/) and choose Runtime → Run all. Edit the last cell to try another flower. The dataset is bundled with scikit-learn. No CSV, credentials or network download of data is required.

## Run locally

Use Python 3.11 or 3.12. Open a terminal in the extracted folder and run

```sh
python -m pip install -r requirements.txt
python pipeline.py
```

Both versions train from scratch and print scores, the confusion matrix, every mistake and an example prediction. The sample [5.1, 3.5, 1.4, 0.2] returns setosa. Supply sepal length, sepal width, petal length and petal width in that order, in centimetres.

## Model choice

The [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) has 150 flowers. A stratified split with seed 42 keeps 40 of each species for training and 10 for evaluation. The pipeline rejects missing, infinite or nonpositive measurements. It adds petal length × width as a size proxy and petal length / sepal length as a proportion. It learns scaling on training data only, then fits logistic regression.

In Task 03, repeated five-fold validation on the 120 training rows gave mean macro F1 of 95.80% with four measurements, 96.13% with six features at C = 1, and 95.95% with tuning. The small difference favours keeping C = 1 without further search. Macro F1 gives each species equal weight.

## Error analysis

| Actual species | Predicted setosa | Predicted versicolor | Predicted virginica |
|---|---:|---:|---:|
| Setosa | 10 | 0 | 0 |
| Versicolor | 0 | 9 | 1 |
| Virginica | 0 | 0 | 10 |

Source row 77 (counting from zero) is a versicolor with measurements [6.7, 3.0, 5.0, 1.7]. The model assigned 50.6% to virginica and 49.2% to versicolor. Both petal measurements fall within the overlapping training ranges for these species (length 4.5–5.1 cm, width 1.5–1.8 cm). That overlap makes the confusion plausible. The scores are model estimates, not calibrated certainty.

## Assumptions and limits

Only the three known species are supported. A different species would still receive one of these labels. Measurements should follow the same conventions as the training data. One error changes accuracy by 3.33 percentage points. Earlier tasks already inspected this evaluation split, so this is a repeatable demonstration, not independent confirmation. A useful next check would use newly collected flowers, especially those near the overlapping ranges.
