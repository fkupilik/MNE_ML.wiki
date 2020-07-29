For linear classifiers, the method feature extraction is used. The feature extraction method is based on averaging time intervals of interest and merging these averages across all relevant EEG channels to get reduced spatio-temporal feature vectors (Windowed means feature extraction, WM). Its code can be found in the following code sample. The method accepts the dataset in the form of a 3D tensor (epochs_count x channels_count x values_count). The method parameters such as the interval after the stimulus from which the feature will be calculated, the number of time windows and the time before the stimulus that was used for epoch extraction are set in the configuration class called _Param_. Then the individual averages are calculated in the given time windows and the output is a 2D tensor (epochs_count x features_count). In our case the features count is 60 (3 channels x 20 time windows). Finally, the result is normalized to zero mean and unit variance. The whole method is shown in the following code sample. 

```python
def windowed_means(out_features, param):
    sampling_fq = param.t_max * 1000 + 1
    temp_wnd = np.linspace(param.min_latency, param.max_latency, param.steps + 1)
    intervals = np.zeros((param.steps, 2))
    for i in range(0, temp_wnd.shape[0] - 1):
        intervals[i, 0] = temp_wnd[i]
        intervals[i, 1] = temp_wnd[i + 1]
    intervals = intervals - param.t_min
    output_features = []
    for i in range(out_features.shape[0]):
        feature = []
        for j in range(out_features.shape[1]):
            time_course = out_features[i][j]
            for k in range(intervals.shape[0]):
                borders = intervals[k] * sampling_fq
                feature.append(np.average(time_course[int(borders[0] - 1):int(borders[1] - 1)]))
        output_features.append(feature)
    out = preprocessing.scale(np.array(output_features), axis=1)
    return out
```