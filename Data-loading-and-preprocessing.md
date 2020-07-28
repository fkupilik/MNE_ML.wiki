The analyzed dataset contains data from 249 subjects. Each subject has its own directory, which contains the _Scenario_ folder with the experiment log and the _Data_ folder with `BrainVision` files.

In the following code sample, the first statement gets the names of all the folders representing the obtained data of the individual subjects, which are located in the directory, which is represented by the path specified in the _param.path_ variable in absolute form. The value of this variable, like other configurable parameters relevant to this experiment, is set in the _Param_ configuration class in the _param.py_ file. The field with the names of these folders is stored in the _dirs_ variable. The cycle ensures the reading of data of all subjects. A file with the extension _.vhdr_ is used when reading `BrainVision` data using `MNE`. The name of this file is original for each subject, but in the _Data_ folder there is only one file of this type for each subject, so its name is found using the _glob()_ function, which returns a list of paths corresponding to a pattern. The name of the subject's _.vhdr_ file is now stored in the _file_name_vhdr_ field at index 0.

The raw data is loaded into the _raw_ variable using the _mne.io.read_raw_brainvision()_ function with parameters name of the _.vhdr_ file and _preload=True_, what ensures the data loading into the memory, which enables following filtering. The raw data is then filtered using high and low pass filters. In the `MNE` it is necessary that all subjects have the same number of channels, in our case 3. `EOG` channel, which was recorded in about half of the subjects, is removed from the raw data.

```python
root, dirs, files = next(os.walk(param.path))

for folder_name in dirs:
    path_file_vhdr = param.path + folder_mame + '/Data/*.vhdr'
    file_name_vhdr = glob(path_file_vhdr)
    raw = mne.io.read_raw_brainvision(file_name_vhdr[0], preload=True)
    raw.filter(l_freq=param.l_freq, h_freq=param.h_freq)
    if (raw.info['nchan'] == 4):
        raw = raw.drop_channels(['EOG'])
```

The thought number of the subject is also stored in the _Data_ folder, specifically in a metadata text file. The thought number must be found due to the extraction of the target epochs. This number is always located on the third line of the metadata text file and its finding is shown in the following code sample.