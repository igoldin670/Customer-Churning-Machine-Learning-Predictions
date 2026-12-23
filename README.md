# Customer churn prediction

A single-file scikit-learn pipeline that predicts whether a telecom customer will leave. It cleans the data, encodes the categories, fits a class-balanced logistic regression, and saves the model for scoring new customers.

**The pipeline runs end to end, but the model does not predict churn on this data.** The sample has only 105 customers. On the 27 held out for testing, it does no better than guessing.

| Metric | Held-out result |
| --- | ---: |
| Accuracy | 0.519 |
| Precision | 0.500 |
| Recall | 0.308 |
| F1 | 0.381 |
| ROC-AUC (0.5 is chance) | 0.456 |

Five-fold cross-validation repeated 10 times agrees, with a mean ROC-AUC of 0.46.

Training also reaches its limit of 2,000 iterations before the model settles, so scikit-learn prints a convergence warning.

## Run it

The script needs pandas 2. It stops with an error on pandas 3, which stores text columns differently.

```bash
pip install "pandas<3" scikit-learn numpy joblib
python main.py --train
```

Training uses the dataset embedded in `main.py`, prints the metrics, and writes `churn_model.joblib`. The same rows are in `customer_churn_sample.csv`.

To score customers, pass a CSV with the same columns. The `Churn` column is optional.

```bash
python main.py --predict customer_churn_sample.csv > predictions.csv
```

The output has one row per customer with `ID`, `churn_probability`, and `churn_pred`, where 1 means the model expects the customer to leave.

## License

See [LICENSE](LICENSE).
