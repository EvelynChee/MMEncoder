# Multi-Modal Continual Learning via Cross-Modality Adapters and Representation Alignment with Knowledge Preservation (ECAI 2025)

Link to paper: https://ebooks.iospress.nl/volumearticle/75854?_gl=1*113zdvc*_up*MQ..*_ga*MTk1NjU0NTgyNC4xNzYxMzE5MTU5*_ga_6N3Q0141SM*czE3NjEzMTkxNTkkbzEkZzAkdDE3NjEzMTkxNTkkajYwJGwwJGgw

## Setup

This implementation has been tested on Python 3.10, Ubuntu 22.04, CUDA 12.2. 

1. Refer to `requirements.txt` package versions used
2. Refer to respective folders in `data` for instructions to prepare dataset
3. Refer to `pretrained` folder for instructions to prepare pretrained models


## Training

Example: To run experiments of our method on AVE and SAMSEMO:

```bash
# AVE
python3 -minclearn --options options/ours_ave.yaml \
    --dump-predictions --batch-size 12 --workers 8  \
    --device <gpu_id> --label ours_ave_T7 --save-model never \
    --data-path <path_to_ave_dataset>

# SAMSEMO
python3 -minclearn --options options/ours_samsemo.yaml \
    --dump-predictions --batch-size 12--workers 8  \
    --device <gpu_id> --label ours_samsemo_T5 --save-model never \
    --data-path <path_to_kitchen_dataset>
```

* To conduct experiments using other incremental learning methods or datasets, change the `--options` arguments in the command to the respective files for the method and dataset. 
* By default, no checkpoints will be saved. To save them after training of each task, add the argument `--save-model task`.


## Results

Your training and evaluation results can be found under the folder [results/dev](results/dev)
