# Task 01 | Iris classification

Open Task01.ipynb in Google Colab and choose Runtime → Run all. No CSV upload is needed. For local use, install numpy, scikit-learn and jupyter with pip and open the notebook in Jupyter.

The [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) contains measurements for three flower species. The notebook uses the copy packaged with scikit-learn.

A stratified 80/20 split reserves 30 flowers before training. A constant guess sets the minimum score to beat. A depth-two decision tree keeps the first model simple. Neither model trains on test flowers.

## Test results

- Constant guess — 10/30 correct (33.33%)
- Shallow tree — 28/30 correct (93.33%)
