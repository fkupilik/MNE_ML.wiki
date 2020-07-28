The analyzed dataset contains data from 249 subjects. Each subject has its own directory, which contains the _Scenario_ folder with the experiment log and the _Data_ folder with `BrainVision` files.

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

