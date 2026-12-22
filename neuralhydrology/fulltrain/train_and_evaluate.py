from neuralhydrology.utils.config import Config
from neuralhydrology.training.basetrainer import BaseTrainer
from pathlib import Path
import xarray as xr
from neuralhydrology.datasetzoo.camelsusburn import CamelsUSBurn
from neuralhydrology.modelzoo.revnetmodified import ModifiedRevnet
from neuralhydrology.evaluation import get_tester
from torch.utils.data.dataloader import DataLoader
from neuralhydrology.evaluation import get_tester
import matplotlib.pyplot as plt
import pickle
from tbparse import SummaryReader
import numpy as np
import torch
import pandas as pd
from neuralhydrology.datasetzoo import get_dataset
import logging
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, median_absolute_error, r2_score

def insert_into_list(lst, index, val):
    if index >= len(lst):
        lst.extend([None] * max(index + 1 - len(lst), len(lst)))
    lst[index] = val

def make_length(lst, length):
    if length > len(lst):
        return lst + [None]*(length - len(lst))
    else:
        return lst[:length]

def use_tag(tag):
    # decide whether to use a given tag
    name = tag.split("/")[-1]
    return name not in {"total_loss", "loss"}


def build_train_valid_steps(df):
    steps = {}
    for row in df.itertuples():
        if not use_tag(row.tag):
            continue
        if row.tag not in steps:
            steps[row.tag] = []
        insert_into_list(steps[row.tag], row.step -1, row.value)
    # out of all tags in steps find the maximum index of non NOne value and clip
    # all lists to that size
    max_len = max([[i for i in range(len(v)) if v[i] is not None][-1] for (k, v) in steps.items()])
    steps = {k: make_length(v, max_len) for (k, v) in steps.items()}
    steps = {k: np.array(v, dtype=float) for (k, v) in steps.items()}
    return steps


def train_trajectory_graph(output_dir):
    fil = next(iter(output_dir.glob("events.*")))
    reader = SummaryReader(str(fil))
    trajectory = build_train_valid_steps(reader.scalars)
    fig, ax = plt.subplots()
    for tag in trajectory:
        x = np.arange(1, len(trajectory[tag]) + 1)
        y = trajectory[tag]
        mask = ~np.isnan(y)
        ax.plot(x[mask], y[mask], label=tag)
    ax.set_xlabel("epoch")
    ax.set_ylabel("metrics")
    ax.set_ylim(-0.5, 1)
    ax.legend()
    ax.set_title("Training trajectory")
    return fig


def metrics_file(output_dir, period, epoch=None):
    path1 = Path(output_dir) / period
    if epoch is not None:
        metricsdir = path1 / f"model_epoch{epoch:03d}"
    else:
        metricsdir = max(path1.glob("model_epoch*"))
    return metricsdir / f"{period}_metrics.csv"




def nse_histogram(output_dir, period, bin_boundaries=[-1, 0, 0.25, 0.5, 0.75], axis=None, epoch=None):
    bin_boundaries = sorted(bin_boundaries)
    if bin_boundaries[-1] >= 1:
        raise ValueError("Invalid bin boundaries")
    runpath = metrics_file(output_dir, period, epoch)
    df = pd.read_csv(runpath)
    min_clip = -10**(10)
    eps = 10**(-8)
    bins = {"NSE":np.array([min_clip] + bin_boundaries + [1 + eps])}
    if axis is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        ax = axis
    col = "NSE"
    if col in bins:
        hist, _ = np.histogram(df[col], bins = bins[col])
        tick_labels = ["$-\\infty$"] + [str(b) for b in bins[col][1:-1] ] + ["1"]
        x_labels = [f"{tick_labels[i]} - {tick_labels[i+1]}" for i in range(len(tick_labels) - 1)]
        ax.bar(x_labels, hist)
        # Formatting
        ax.set_title(f"{col} histogram")
        ax.set_xlabel(f"{col} range")
        ax.set_ylabel("Frequency")
        ax.legend()
    return ax

def daily_accuracy_metrics(directory, period, freq="1D", target_var="QObs(mm/d)"):
    simulated_results_file = metrics_file(directory, period).parent.parent / "sim.pkl"
    with open(simulated_results_file, "rb") as fil:
        simulated_results = pickle.load(fil)
    basins = simulated_results.keys()
    results_dict = {}
    metrics_calculators = {"rmse":root_mean_squared_error, "mae":mean_absolute_error, "medae":median_absolute_error, "r2":r2_score}
    for basin in basins:
        sim = simulated_results[basin][freq][target_var]["sim"]
        obs = simulated_results[basin][freq][target_var]["obs"]
        all_days = np.array(sorted([int(kk) for kk in obs.keys()]))
        n_days = 1 - all_days[0]
        all_days = n_days + all_days
        sim_data = {}
        obs_data = {}
        for day in all_days:
            sim_data[day] = sim[str(day - n_days)]
            obs_data[day] = obs[str(day - n_days)]
            # Filter out nans
            nan_mask = np.logical_and(~np.isnan(sim_data[day]), ~np.isnan(obs_data[day]))
            sim_data[day], obs_data[day] = sim_data[day][nan_mask], obs_data[day][nan_mask]
        results_dict[basin] = {k: {day: metrics_calculators[k](obs_data[day], sim_data[day]) for day in all_days} for k in metrics_calculators}
        results_dict[basin]["days"] = all_days
    return results_dict
        




def hydrograph_graphs(output_dir, period, basins=None, frequencies=None, target_vars=None, timesteps=None):
    graphs = {}
    simulated_results_file = output_dir / period /"sim.pkl"
    with open(simulated_results_file, "rb") as fil:
        simulated_results = pickle.load(fil)
    if not basins:
        basins = simulated_results.keys()
    for basin in basins:
        graphs[basin] ={}
        if not frequencies:
            frequencies = simulated_results[basin].keys()
        for freq in frequencies:
            graphs[basin][freq] = {}
            if not target_vars:
                target_vars = simulated_results[basin][freq].keys()
            for var in target_vars:
                graphs[basin][freq][var] = {}
                if not timesteps:
                    timesteps = [int(ts) for ts in simulated_results[basin][freq][var]["sim"].keys()]
                for timestep in timesteps:
                    
                    fig, ax = plt.subplots()
                    ax.plot(simulated_results[basin][freq][var]["date"], simulated_results[basin][freq][var]["obs"][str(timestep)], label="observed")
                    ax.plot(simulated_results[basin][freq][var]["date"], simulated_results[basin][freq][var]["sim"][str(timestep)], label="simulated")
                    ax.set_xlabel("Date")
                    ax.set_xlabel(var)
                    ax.legend()
                    ax.set_title(f"Real vs observed {var}, timestep {timestep} frequency {freq} in basin {basin}")
                    graphs[basin][freq][var][timestep] = fig
    return graphs
                

def get_evaluation_results(cfg, period):
    simulated_results_file = Path(cfg.run_dir) / period / "sim.pkl"
    simulated_results_file.parent.mkdir(parents=True, exist_ok=True)
    tester = get_tester(cfg=cfg, run_dir=cfg.run_dir, period=period, init_model=True)
    results = tester.evaluate(epoch=None, save_results=True, save_all_output=cfg.save_all_output, metrics=cfg.metrics)
    def get_all_simulations(results: xr.Dataset):
        simulation_maker = {}
        for basin in results:            
            simulation_maker[basin] = {}
            for freq in results[basin]:               
                simulation_maker[basin][freq] = {}
                dataset = results[basin][freq]["xr"]
                for name in dataset.data_vars:
                    variable = name[:-4]
                    if variable not in simulation_maker[basin][freq]:
                        simulation_maker[basin][freq][variable] = {}
                    simulation_maker[basin][freq][variable]["date"] = dataset[name].coords['date'].values
                    if name[-4:] == "_obs":
                        series = "obs"
                    elif name[-4:] == "_sim":
                        series = "sim"
                    simulation_maker[basin][freq][variable][series] = {}
                    
                    for time_step in dataset[name].coords['time_step'].values:
                        simulation_maker[basin][freq][variable][series][str(time_step)] = dataset[name].sel(time_step=time_step).to_numpy()
        return simulation_maker
    simulated_results = get_all_simulations(results)
    with open(simulated_results_file, "wb") as fil:
        pickle.dump(simulated_results, fil)
    return simulated_results
    

                        



def train_and_evaluate(cfg, trainer_fn=BaseTrainer, pre_train_hooks = []):
    """
      Do full training and evaluation cycle and 
      return run directory
    """
    
    LOGGER = logging.getLogger(__name__)
    trainer = trainer_fn(cfg)
    trainer.initialize_training()
    dataset = trainer.loader.dataset   
    # access each sample once in the dataset in the main memory so that
    # data loader workers can share the physical cache saving memory
    LOGGER.info(f"Accessing each sample in train dataset")
    # for ds in tqdm(dataset, "Loading dataset into the cache"):
    #     ffg = ds
    # characterize nan in streamflow data
    def nan_streaks(tensor):
        isnan = torch.isnan(tensor)
        values, counts = torch.unique_consecutive(isnan, return_counts=True)
        return list(zip(values, counts))
    for basin in dataset.basins:
        print(f"Basin {basin}")
        for freq in dataset.frequencies:
            print(f"\t{freq}: Date {dataset._dates[basin][freq][0]} - {dataset._dates[basin][freq][-1]}")
            print("\t", nan_streaks(dataset._y[basin][freq]))  
    batch_size, collate_fn, num_workers = trainer.loader.batch_size, trainer.loader.collate_fn, trainer.loader.num_workers
    del trainer.loader
    # Replace data loader with a persistent worker data loader
    trainer.loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn, num_workers=num_workers, persistent_workers=True)
    # Apply all pre training hooks. It can call for making any modifications to the trainer
    # before training as the caller demands
    if pre_train_hooks:
        for hook in pre_train_hooks:
            trainer = hook(trainer)
    trainer.train_and_validate()
    train_dir = trainer.cfg.train_dir.parent
    trajectory_file = train_dir / "trajectory.pkl" 
    fil = next(iter(train_dir.glob("events.*")))
    reader = SummaryReader(str(fil))
    trajectory = build_train_valid_steps(reader.scalars)
        # start_evaluation(cfg=cfg, 
        #     run_dir=cfg.run_dir, 
        #     epoch=None, 
        #     period="test"
        # )
    state_dict = {k:v.clone() for k,v in trainer.model.state_dict().items()}
    with open(trajectory_file, "wb") as fil:
        pickle.dump(trajectory, fil)
    # Get evaluation for alll test train and validation periods
    test_results = get_evaluation_results(cfg, "test")
    train_results = get_evaluation_results(cfg, "train")
    valid_results = get_evaluation_results(cfg, "validation")
    return train_dir

if __name__ == "__main__":
    results = daily_accuracy_metrics("/bsuhome/manishadhikari/goodfire/practice-neural-hydrology/neuralhydrology/runs/test_run_0912_140242", "test")
    results = daily_accuracy_metrics("/bsuhome/manishadhikari/goodfire/practice-neural-hydrology/neuralhydrology/runs/test_run_0912_162606", "test")


