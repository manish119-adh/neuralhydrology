from pathlib import Path
import torch

from neuralhydrology.modelzoo.revnetmodified import ModifiedRevnet
from neuralhydrology.utils.config import Config
def load_model(model, output_path, epoch=None):
    if epoch is not None:
        model_file = Path(output_path) / f"model_epoch{epoch:03d}.pt"
    else:
        model_file = max(Path(output_path).glob("model_epoch*.pt"))
    with open(model_file, "rb") as fil:
        model_weights = torch.load(fil)
    model.load_state_dict(model_weights)

if __name__ == "__main__":
    dir_ = "/bsuhome/manishadhikari/goodfire/practice-neural-hydrology/neuralhydrology/notebooks/burndata/runs/test_run_0212_165754"
    cfg = Config(Path("/bsuhome/manishadhikari/goodfire/practice-neural-hydrology/neuralhydrology/notebooks/burndata/1_basin.yml"), dev_mode=True)
    dict_config = cfg.as_dict()
    validate_basins_nums = 30
    basin_list = "/bsuhome/manishadhikari/goodfire/practice-neural-hydrology/neuralhydrology/notebooks/burndata/1_basin_burn.txt"
    burn_basins_cfg  = {
        "daily_input_size":7, 
        "daily_hidden_size":20, 
        "burn_input_size":5,
        "burn_hidden_size1":4, 
        "burn_hidden_size2":3,
        "burn_kernel_size1":5, 
        "burn_kernel_size2":5,
        "daily_layers":2,
        "ar_inputs":True,
        "cross_validation_stride":20, 
        "predict_last_n":50,
        "n_folds":5,
        "seq_len":365,
        "n_initial_points":5,
        "n_calls":60,
        "verbose":1,
        "train_dir":"notebooks/burndata/runs",
        "data_dir":"../../data/CAMELS_US",
        "hidden_size":20, 
        #"train_burn_start_dates":{"01013500":"1986-12"},
        # "train_burn_end_dates":{"01013500":"2010-01"},
        "month_emb_dim":4,
        "model":"revnet",
        "dataset":"camels_us_burn",
        "hyperopt_checkpoints":"notebooks/burndata/runs/checkpoints.pkl",
        "train_basin_file": basin_list,
        "test_basin_file": basin_list,
        "validation_basin_file": basin_list,
        "validate_n_random_basins": validate_basins_nums
        
    }

    base_cfg_burn_basins = dict_config | burn_basins_cfg
    model = ModifiedRevnet(Config(base_cfg_burn_basins, dev_mode=True))
    load_model(model, dir_)
    gh=0

