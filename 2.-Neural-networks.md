For the implementation of convolutional and recurrent neural networks, the parent class called _NN_ was created. It contains methods that are the same for both types of networks, namely the method for building, training and testing the network.

The following code sample shows a method for building a neural network model that consists of calling the _compile()_ method over an instance of the _Sequential_ class from the _Keras_ library.

```python
def compile(self):
        self.model.compile(loss='binary_crossentropy', optimizer='adam', metrics=[auc, 'binary_accuracy', keras_metrics.precision(), keras_metrics.recall()])
```

The parameters of this method are binary crossentropy as a loss function, Adam's optimizer and selection of monitored metrics precision and recall from the library `keras-metrics`, binary accuracy from the library `Keras` and AUC, which must be implemented manually. The calculation is shown in the following sample.

```python
def auc(y_true, y_pred):
    auc = tf.metrics.auc(y_true, y_pred)[1]
    K.get_session().run(tf.local_variables_initializer())
    return auc
```

In the next code sample is shown the method for training the deep learning model. The first line of the method is the inizialization of the `Keras` library callback entity, which ensures that model training ends if the value of the validation loss function does not improve in five consecutive iterations of training. This is followed by a call to the _fit()_ method, which starts the training loop with the training and validation dataset. The number of training iterations in the _Param_ class is set to 30 and the batch size to 16. The _verbose_ parameter defines the level of logging to the console and can take values 0 for no logging to the console, 1 for detailed logging of each learning iteration, and 2 for a one-line statement for each iteration. It is set to 2 in the configuration class. The monitored metrics are then extracted from the training process recording and returned.

```python
def fit(self, x_train, y_train, x_val, y_val):
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, verbose=1, mode='auto')
    hist = self.model.fit(x_train, y_train, epochs=self.param.epochs, batch_size=16, shuffle=True, callbacks=[early_stopping], verbose=self.param.verbose, validation_data=(x_val, y_val))
    val_metrics = [hist.history['val_auc'][-1], hist.history['val_binary_accuracy'][-1], hist.history['val_precision'][-1], hist.history['val_recall'][-1]]
    return val_metrics
```

The last method, which is common for both types of neural networks, is the method for testing a trained model called _evaluate()_ and is found in the following code sample. The purpose of this method is to call a test method from the `Keras` library with passed test data, which returns an array of the required metrics, in which the first position is the value of the test loss function, which is not among the monitored metrics, and therefore is removed from the field.

```python
def evaluate(self, x_test, y_test):
    metrics = self.model.evaluate(x_test, y_test, verbose=self.param.verbose)
    del metrics[0]
    return metrics
```

For the initialization of the recurrent and convolutional neural network, separate classes are created. Both of them inherit the _NN_ class and contain only the initialization method.

In the following code sample is shown the initialization of the LSTM neural network.

```python
def __init__(self, channels, time_samples, param):
    dropout = .25
    self.model = Sequential()
    self.model.add(LSTM(input_shape=(channels, time_samples), units=100, return_sequences=True, activation='relu'))
    self.model.add(BatchNormalization())
    self.model.add(Dropout(dropout))
    self.model.add(LSTM(units=50, return_sequences=False, activation='relu'))
    self.model.add(BatchNormalization())
    self.model.add(Dropout(dropout))
    self.model.add(Dense(units=2, activation='softmax'))
    self.param = param
    self.compile()
```

And in the last code sample is shown the initialization of the convolutional neural network.
```python
def __init__(self, channels, time_samples, param):
    self.model = Sequential()
    self.model.add(Conv2D(6, (3, 3), activation='elu', input_shape=(channels, time_samples, 1)))        
    self.model.add(BatchNormalization())
    self.model.add(Dropout(0.5))
    self.model.add(AveragePooling2D(pool_size=(1, 8)))
    self.model.add(Flatten())
    self.model.add(Dense(100, activation='elu'))
    self.model.add(BatchNormalization())
    self.model.add(Dropout(0.5))
    self.model.add(Dense(2, activation='softmax'))
    self.param = param
    self.compile()
```
