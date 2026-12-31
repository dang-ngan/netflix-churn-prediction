# Predicting Customer Churn for a Streaming Service

This project builds models to predict which subscribers of a streaming service will cancel their subscription, and looks at which customer characteristics are most closely linked to churn. Knowing who is likely to leave makes it possible to target retention offers at the right customers instead of everyone.

## Data

The data come from the Netflix Engagement Dataset, which has 3,500 subscribers and 14 variables on engagement, subscription details, payment history and demographics. There are no missing values. About 11% of the subscribers churned, so the data are strongly imbalanced, with roughly eight customers who stayed for every one who left.

To run the notebook, place `Netflix Engagement Dataset.csv` in the same folder as the notebook.

## Method

Categorical variables were encoded as numbers and all features were standardised. Forward selection with a logistic regression was then used to choose the most useful features. Customer satisfaction score was not selected, which makes sense since it moves almost one to one with engagement rate.

The data were split into 70% for training and 30% for testing. Three models were compared.

- Logistic regression, used as a simple baseline.
- A decision tree with a maximum depth of five.
- A random forest with a maximum depth of five.

Because so few customers churn, accuracy is not a useful measure here. A model that predicts that nobody leaves would already be right about 89% of the time. The models are therefore compared on precision, recall, F1 score and the area under the precision-recall curve, and checked with five-fold cross-validation.

## Results

Two variables stand out. Customers with delayed payments are much more likely to churn (the correlation between paying on time and churning is −0.47), and customers who have subscribed for longer are less likely to leave (−0.37). The other variables, such as age, income, genre and region, have almost no relationship with churn.

![Correlations between the selected features and churn](churn_correlations.png)

| Model | Precision | Recall | F1 score | PR-AUC | Cross-validated F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic regression | 0.99 | 0.78 | 0.87 | 0.86 | 0.86 (± 0.04) |
| Decision tree | 0.93 | 0.79 | 0.85 | 0.89 | 0.86 (± 0.04) |
| Random forest | 1.00 | 0.79 | 0.88 | 0.90 | 0.86 (± 0.04) |

All three models perform similarly. The random forest does slightly best on the test set. It found 99 of the 125 customers who churned and did not wrongly flag any customer who stayed. In practice, this means a retention campaign based on the model would reach about four in five customers who are about to leave without wasting offers on loyal customers. The remaining 26 churners were missed, and lowering the decision threshold would catch more of them at the cost of some false alarms.

![Confusion matrix for the random forest](confusion_matrix_random_forest.png)

Since the cross-validated scores are close to the test scores, the models do not appear to be overfitting.

## Limitations

Feature selection and scaling were done on the full dataset before the train-test split, so a small amount of information from the test set may have leaked into the models. Doing these steps inside a pipeline fitted only on the training data would give a cleaner estimate.

Categorical variables such as region and genre were label encoded, which gives them an artificial order. One-hot encoding would be more appropriate, although these variables matter little for churn here.

The default 0.5 threshold was used for all models. Since missing a churner is usually more costly than an unnecessary offer, choosing the threshold based on the cost of each error would make the model more useful in practice.

## Files

`churn_analysis.ipynb` contains the data cleaning, feature selection, models and evaluation.

To run the notebook, install the following packages.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

Course group project, Aalto University.
