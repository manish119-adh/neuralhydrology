from neuralhydrology.training.basetrainer import BaseTrainer
from neuralhydrology.utils.config import Config
from neuralhydrology.hyperparameters.hyperopt import optimize as hyperoptimize
from skopt.space import Integer, Categorical, Real

    


def start_training(cfg: Config):
    """Start model training.
    
    Parameters
    ----------
    cfg : Config
        The run configuration.

    """
    # MC-LSTM is a special case, where the head returns an empty string but the model is trained as regression model.
    if cfg.head.lower() in ['regression', 'gmm', 'umal', 'cmal', '']:
        trainer = BaseTrainer(cfg=cfg)
    else:
        raise ValueError(f"Unknown head {cfg.head}.")
    trainer.initialize_training()
    trainer.train_and_validate()





if __name__ == "__main__":
    print("Staring job")
    from pathlib import Path
    import sys
    from neuralhydrology.fulltrain.train_and_evaluate import train_and_evaluate, train_trajectory_graph, hydrograph_graphs, nse_histogram
    option_kv = [opts.split("=", 2) for opts in sys.argv[1:]]
    option_dict = {opts[0]:(opts[1] if len(opts)== 2 else True) for opts in option_kv}

    cfg = Config(Path("notebooks/burndata/1_basin.yml"), dev_mode=True)
        # Add additional configuration
    dict_config = cfg.as_dict()
    full_config = ({
        "daily_input_size":7, 
        "daily_hidden_size":20, 
        "burn_input_size":5,
        "burn_hidden_size1":4, 
        "burn_hidden_size2":3,
        "burn_kernel_size1":5, 
        "burn_kernel_size2":5,
        "daily_layers":2,
        "burn_n_layers":2,
        "ar_inputs":False,
        "cross_validation_stride":20, 
        "predict_last_n":50,
        "n_folds":5,
        "n_initial_points":5,
        "n_calls":60,
        "verbose":1,
        "train_dir":"notebooks/burndata/runs",
        "data_dir":"data/CAMELS_US",
        "hidden_size":20, 
        #"train_burn_start_dates":{"01013500":"1986-12"},
        # "train_burn_end_dates":{"01013500":"2010-01"},
        "month_emb_dim":4,
        "model":"revnetv2",
        "dataset":"camels_us_burn",
        "hyperopt_checkpoints":"notebooks/burndata/runs/checkpoints.pkl"
        
        })  
    if option_dict.get("dir", False):
        output_dir = Path(option_dict["dir"])
    else:
        reduced_basin_list = "notebooks/burndata/1_basin_partial.txt"
        burnonly_basin_list = "notebooks/burndata/1_basin_burn.txt"
        all_basins_list = "notebooks/burndata/1_basin.txt"
        validation_basin_full = 50
        validation_basin_burn = 30
        validation_basin_reduced = 10 
        dict_config.update(full_config)

        if option_dict.get("debug", False):
            basin_list = reduced_basin_list
            validate_basins_num = validation_basin_reduced
        elif option_dict.get("burnedbasins", False):
            basin_list = burnonly_basin_list
            validate_basins_num = validation_basin_burn
        else:
            basin_list = all_basins_list
            validate_basins_num = validation_basin_full
        # add swe to predictors
        dict_config["dynamic_inputs"] = dict_config["dynamic_inputs"] + ["swe(mm)_daymet", "SWE(mm)_maurer", "SWE(mm)_nldas"]
        dict_config["train_basin_file"] = basin_list
        dict_config["test_basin_file"] = basin_list
        dict_config["validation_basin_file"] = basin_list
        dict_config["validate_n_random_basins"] = validate_basins_num  
        if option_dict.get("ar", False):
            print("Confirming AR Inputs")
            dict_config["ar_inputs"] = True
            if option_dict.get("longforecast", False):
                dict_config["long_forecast"] = True
        if option_dict.get("noburn", False):
            print("Confirming no burn")
            dict_config["noburn"] = True
        cfg = Config(dict_config, dev_mode=True) # Update config
        output_dir = train_and_evaluate(cfg, pre_train_hooks=[lambda x:x])
    traj_graph = train_trajectory_graph(output_dir)
    basins = ['01013500','01022500']
    timesteps=[0, -1, -3, -7 -cfg.predict_last_n]
    freqs=['1D']
    vars = ['Q m(m)']
    # hydrographs = hydrograph_graphs(output_dir, timesteps=timesteps)
    # hydrographs = hydrograph_graphs(output_dir, basins=basins, frequencies=freqs, target_vars=vars, timesteps=timesteps)
    nse_hist = nse_histogram(output_dir, "test")
    # nse_hist = nse_histogram(output_dir, bin_boundaries=[-1, 0.7,  0], epoch=50)
    nse_hist.savefig(output_dir / "test" / "hist.png")
    gh = 9


    

    
    


