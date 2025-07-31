## SAMSEMO Dataset
1. Create folder `pkl` with files from https://huggingface.co/datasets/SamsungNLP/SAMSEMO/tree/main/data/pkl_files
2. Create folder `raw` with extracted zip folders `DE`, `EN`, `ES`, `KO`, `PL` from https://huggingface.co/datasets/SamsungNLP/SAMSEMO/tree/main/data
3. Preprocess video frames to crop faces:
    1. Clone code for MARLIN model from 
    2. Copy script `samsemo_preprocess.py` to folder `MARLIN/preprocess`
    3. Update paths in script accordingly to read images from the `raw` folder
    4. Run script to generate cropped faces, saved under a new folder `face`
4. You should have the following structure:
    ```
    .
    ├── face
        ├── DE              
        ├── ...              
        └── PL
    ├── pkl
        ├── samsemo_de_article.pkl              
        ├── ...              
        └── samsemo_pl_article.pkl
    ├── raw
        ├── DE              
        ├── ...              
        └── PL
    ├── splits
        ├── test_split_DE.txt              
        ├── ...              
        ├── train_split_DE.txt              
        ├── ...              
    ├── ...              
    └── meta.pkl
    ```


