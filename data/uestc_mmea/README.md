## UESTC_MMEA Dataset
1. Download `UESTC-MMEA-CL.zip` from https://ivipclab.github.io/publication_uestc-mmea-cl/mmea-cl/ and extract folder
2. Extract accelerator data and video frames using scripts `process_sensor_MonoSelfPAB.py` and `extract_frames.py` respectively
3. You should have the following structure:
    ```
    .
    ├── UESTC-MMEA-CL
        ├── accelerator_MonoSelfPAB              
        ├── rgb              
        ├── ...              
        ├── train.txt            
        └── test.txt
    ├── ...              
    ├── normalization_params_STFT_feats78_seqlen599_mean.csv       
    └── normalization_params_STFT_feats78_seqlen599_std.csv
    ```

```python

```
