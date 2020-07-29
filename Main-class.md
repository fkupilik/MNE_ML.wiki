This is a description of the _main.py_ file, which is used to start and control the program. The first part of its code is shown in the following sample. First, the user has to select the type of the classifier. He has a choice of 4 options _'svm', 'lda', 'cnn', 'rnn'_. Then the configuration class with all the necessary parameters defined for this experiment is initialized. Then the analyzed dataset is completely loaded. If the convolutional neural network is selected, a unit dimension is added to the format of the loaded dateset and, if a linear classifier is selected, the windowed means feature extraction method is used.

```python
type = 'svm' # choose from 'svm', 'lda', 'cnn', 'rnn'
param = Param()
X, Y = data_loading.read_data(param)
if type == 'cnn':
    X = np.expand_dims(X, 3)
elif type == 'lda' or type == 'svm':
    X = windowed_means(X, param)
```

This is followed by the division of the dataset into a training and test set in a ratio of 75:25 and the initialization of the _ShuffleSplit_ class from the `scikit-learn` library, which in the cross-validation loop ensures random division of the training dataset into a learning set, and a validation set, also in a ratio of 75:25. The number of iterations of Monte-Carlo cross-validation is set to 30. In each iteration, the corresponding classifier is initialized, training with the training and validation set is started. After completing the training process, the model is evaluated and the metrics are obtained. All results are stored and after completing a given number of iterations of cross-validation averaged including their standard standard deviations, and written to the console under individual categories and metrics.

```python
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=param.test_part, random_state=0, shuffle=True)
val = round(param.validation_part * x_train.shape[0])
shuffle_split = ShuffleSplit(n_splits=param.cross_val_iter, test_size=val, random_state=0)
val_results = []
test_results = []
for train, validation in shuffle_split.split(x_train):
    if type == 'cnn':
        model = cnn.CNN(x_train.shape[1], x_train.shape[2], param)
    elif type == 'rnn':
        model = rnn.RNN(x_train.shape[1], x_train.shape[2], param)
    elif type == 'lda':
        model = linear.LinearClassifier(LinearDiscriminantAnalysis(solver='eigen', shrinkage='auto'))
    else:
        model = linear.LinearClassifier(SVC(cache_size=500))

    validation_metrics = model.fit(x_train[train], y_train[train], x_train[validation], y_train[validation])
    val_results.append(validation_metrics)

    test_metrics = model.evaluate(x_test, y_test)
    test_results.append(test_metrics)
```