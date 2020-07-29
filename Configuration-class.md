The configuration class called _Param_ contains all the configurable parameters relevant to this experiment. The first section of this class defines values for data preprocessing, including the path to the dataset directory, high-pass and low-pass values for filtering, the interval around the stimulus for the epoch extraction, the baseline correction interval, the peak-to-peak amplitude value for artifact removal, and the scaling constant for conversion from _V_ to _μV_. 

In the second section, the values required for feature extraction windowed means method are defined. The interval values and the number of features are defined. 

The last section contains required by the classification. The relative sizes of the test and validation dataset, the number of iterations of cross-validation and the number of iterations of neural network learning, and the level of logging are defined.

The class is demonstrated in the following sample.

```python
class Param:
    def __init__(self):
        #preprocessing
        self.path = '/home/filip/Dokumenty/FAV/DIP/PROJECT_DAYS_P3_NUMBERS_ROZBALENA/'
        self.l_freq = 0.1
        self.h_freq = 30
        self.t_min = -0.2
        self.t_max = 1
        self.baseline = (-0.2, 0)
        self.amplitude = 150e-6
        self.scaling = 1e6

        #features extraction
        self.min_latency = 0.3
        self.max_latency = 1
        self.steps = 20

        #classification parameters
        self.test_part = 0.25
        self.validation_part = 0.25
        self.cross_val_iter = 30
        self.epochs = 30
        self.verbose = 2
```