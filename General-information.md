This experiment replicates the experiment performed [here](https://doi.org/10.1016/j.bspc.2019.101837), but this experiment is completely implemented in Python.

## Used dataset

The used dataset was collected in the experiment called Guess the number, which has been done by the researchers from the neuroinformatics laboratory at the University of West Bohemia at the turn of 2014/2015. Guess the number is a simple P300-based brain-computer interface experiment. Its aim is to ask the measured participant to pick a number between 1 and 9 and concentrate on it. Then, he or she is exposed to corresponding visual stimuli and experimenters try to guess the number thought while they are observing event-related potential waveforms on-line. 250 school-age children participated in the experiments that were carried out in elementary and secondary schools in the Czech Republic. The dataset is stored in the `BrainVision` format. Complete description of the dataset is available [here](https://www.nature.com/articles/sdata2016121).

## Experiment description

The main idea of this experiment is to classify epochs into two classes. The goal is to recognize whether a given epoch corresponds to the thought number (target epoch) or not (non-target epoch).

For data loading and preprocessing is used the `MNE` library. The data are filtered with low-pass and high-pass filter and the artifact removal is done by the peak-to-peak amplitude rejection. 

Two linear classifiers and two neural networks are implemented for epochs classification.

### Linear classifiers

Linear discriminant analysis and Support vector machines are implemented using the `scikit-learn` library. For linear classifiers, the feature extraction method is used. It is based on averaging time intervals of interest and merging these averages across all relevant EEG channels to get reduced spatio-temporal feature vectors (Windowed means feature extraction, WM).

### Neural networks
Convolutional neural network and recurrent neural network are implemented using the `Keras` library.



Sem popsat něco obecně o experimentu, dát odkaz na popis dat a sepsat metody předzpracování, co jsou použitý, a hodit sem obrázky neuronek a napsat, co bude použitý za lineární klasifikátory