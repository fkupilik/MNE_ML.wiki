For the linear classifiers implemented using the `scikit-learn` library, the _LinearClassifier_ class has been created, which contains methods for initializing, training and testing the classification model.

Methods for model initialization and its training can be found in the following sample. The initialization method only writes the created instance of the _LinearDiscriminantAnalysis_ or _SVC_ class from the `scikit-learn` library to a variable called _model_. The training method contains a calling of the _fit()_ method of the classifier's class from the `scikit-learn` library with the training dataset. `Scikit-learn` library's training method accepts the set of labels in the form of an index representing the class assignments, which means that for the target epoch it will be 1 and for the non-target epoch 0. Therefore, from the set of labels created for the `Keras` library, only the label in the first position that indicates class assignment will always be extracted. The _evaluate()_ method is used for the evaluation with the validation dataset and will be described below.

```python
def __init__(self, model):
    self.model = model

def fit(self, x_train, y_train, x_val, y_val):
    self.model.fit(x_train, y_train[:, 0])
    return self.evaluate(x_val, y_val)
```

The following code sample shows the evaluation method, which is used to test the classifier and determine the monitored metrics. The `scikit-learn` library provides an automatic method for validating the classification, but it returns only the accuracy metric. If we want to get the other metrics, we must calculate them manually from the model predictions. Therefore, in this method, for all tested samples the _predict()_ method is used to get the model's classification predictions. Results are stored in the _predictions_ variable. The corresponding correct assignments are stored in the variable called _real_outputs_. From these two fields, the monitored metrics are calculated using the `scikit-learn` library methods in the _metrics_ package.

```python
def evaluate(self, x_test, y_test):
    predictions = []
    real_outputs = []
    for i in range(x_test.shape[0]):
        pattern = x_test[i, :].reshape(1, -1)
        prediction = self.model.predict(pattern)
        predictions.append(prediction[0])
        real_outputs.append(y_test[i, 0])
    auc = metrics.roc_auc_score(real_outputs, predictions)
    acc = metrics.accuracy_score(real_outputs, predictions)
    prec = metrics.precision_score(real_outputs, predictions)
    recall = metrics.recall_score(real_outputs, predictions)
    return [auc, acc, prec, recall]
```