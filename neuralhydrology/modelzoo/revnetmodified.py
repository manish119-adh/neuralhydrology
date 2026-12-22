
from  neuralhydrology.modelzoo.basemultiseries import BaseMultiSeries
from neuralhydrology.modelzoo.casualconv import CasualConv1D
from neuralhydrology.modelzoo.head import get_head
import torch.nn as nn
from torch.nn import LSTM
from typing import List, Dict
import torch
import numpy as np
from neuralhydrology.utils.decorators import ignoreextraforward
from neuralhydrology.utils.config import Config
from neuralhydrology.modelzoo.newarlstm import LongARLSTM
import torch.nn.functional as F




class ModifiedRevnet(BaseMultiSeries):

    def __init__(self, cfg: Config):
        lstm_input, lstm_hidden = cfg.as_dict()["daily_input_size"], cfg.as_dict()["daily_hidden_size"]
        month_emb_dim = cfg.as_dict()["month_emb_dim"] # month embedding dimensions
        autogregresive_input = cfg.as_dict().get("ar_inputs", False)
        n_layers = cfg.as_dict().get("daily_layers", 3)
        dropput = cfg.as_dict().get("daily_dropout", 0.0)
        noburn = cfg.as_dict().get("noburn", False)
        long_forecast = cfg.as_dict().get("long_forecast", False)
        prediction_length = cfg.predict_last_n
        model1 = ModifiedRevnet.Model1(lstm_input, lstm_hidden, num_layers=n_layers, dropout=dropput, autoregressive_input=autogregresive_input, prediction_length=prediction_length, long_forecast=long_forecast)
        conv1dinput, hidden1, hidden2, kernel1, kernel2 = cfg.as_dict()["burn_input_size"], cfg.as_dict()["burn_hidden_size1"], cfg.as_dict()["burn_hidden_size2"], cfg.as_dict()["burn_kernel_size1"], cfg.as_dict()["burn_kernel_size2"]
        model2 = ModifiedRevnet.Model2(conv1dinput, hidden1, hidden2, kernel1, kernel2, month_emb_dim=month_emb_dim, noburn=noburn )
        model_dictionary = nn.ModuleDict({"lstm": model1, "conv": model2})
        final_hidden_size = cfg.hidden_size
        static_size = len(cfg.static_attributes)
        burn_area_res = cfg.as_dict().get("burn_area_resolution_days", None)
        aggregator = ModifiedRevnet.Aggregator(lstm_hidden, hidden2, static_size, final_hidden_size, burn_area_resolution_days = burn_area_res)
        super(ModifiedRevnet, self).__init__(cfg, aggregator, model_dictionary)
        self.head = get_head(cfg=cfg, n_in=final_hidden_size, n_out=self.output_size)

    


    @ignoreextraforward
    class Model1(nn.Module):
        def __init__(self, input_size, hidden_size, prediction_length, dropout=0.0, num_layers=1, autoregressive_input=False, long_forecast=False):
            """
            It is an LSTM model with daily forcings.
            Autoregressive_index is the index of autoregressive
            """
            super(ModifiedRevnet.Model1, self).__init__()
            self.autoregressive = autoregressive_input
            self.pred_len = prediction_length
            self.long_forecast = long_forecast
            if not self.autoregressive:
                self.lstm = nn.LSTM(input_size=input_size, num_layers=num_layers, hidden_size=hidden_size, dropout=dropout, batch_first=True)
            elif not self.long_forecast:
                self.lstm = LongARLSTM(num_layers, input_size, int(autoregressive_input), hidden_size, prediction_length, dropout)
            else:
                self.lstm = nn.LSTM(input_size=input_size + int(autoregressive_input), num_layers=num_layers, hidden_size=hidden_size, dropout=dropout, batch_first=True)
            
            

        def mask(self, x_d_1D):
            #TODO mask out autoregressive inputs from the daily data
            if not self.autoregressive_indices:
                return x_d_1D
            x_d_1D = x_d_1D.clone()
            x_d_1D[:, :, self.autoregressive_indices] = 0
            return x_d_1D


        def forward(self, x_d_1D, x_r_1D):
            if self.autoregressive and x_r_1D is None:
                raise ValueError("Model requires autoregressive inputs")
            if self.autoregressive:
                if not self.long_forecast:
                    unmasked_h, _ = self.lstm(x_d_1D, x_r_1D) # output makes the hidden step
                else:
                    
                    masked_input = torch.cat([x_d_1D, F.pad(x_r_1D[:, :-self.pred_len, :], (0, 0, 0, self.pred_len))], dim=-1)
                    unmasked_h, _ = self.lstm(masked_input)
            else:
                unmasked_h, _ = self.lstm(x_d_1D)
                # No autoregressive inputs so leave outputs as it is
            return unmasked_h[:, -self.pred_len:, :]

           
            

    @ignoreextraforward
    class Model2(nn.Module):
        def __init__(self, input_size, hidden1, hidden2, kernel1, kernel2, month_emb_dim, dilation_factor=2, noburn=False):
            super(ModifiedRevnet.Model2, self).__init__()
            self.noburn = noburn
            self.output_dim = hidden2
            if not self.noburn:
                self.conv1d = nn.Sequential(
                    CasualConv1D(in_channels = input_size + month_emb_dim, out_channels = hidden1, kernel_size = kernel1 ),
                    nn.GELU(),
                    CasualConv1D(in_channels = hidden1, out_channels = hidden2,kernel_size = kernel2),
                    nn.GELU(),
                    CasualConv1D(in_channels = hidden2, out_channels = hidden2,kernel_size = kernel2, dilation = dilation_factor),
                    nn.GELU(),
                    CasualConv1D(in_channels = hidden2, out_channels = hidden2,kernel_size = kernel2, dilation = dilation_factor * dilation_factor),
                    nn.GELU(),
                    CasualConv1D(in_channels = hidden2, out_channels = hidden2,kernel_size = kernel2, dilation = round(dilation_factor**3)),
                    nn.GELU(),
                    CasualConv1D(in_channels = hidden2, out_channels = hidden2,kernel_size = kernel2, dilation = round(dilation_factor**4)),
                    nn.GELU(),
                    CasualConv1D(in_channels = hidden2, out_channels = hidden2,kernel_size = kernel2, dilation = round(dilation_factor**5)),
                    nn.GELU()
            )
            # learnable month embeddings
            self.month_embeddings = nn.Embedding(num_embeddings=12, embedding_dim=month_emb_dim)

        def forward(self, xburn, end_month):
            # convert from end month index to month embeddings
            if self.noburn:
                # just return zero tensor
                return torch.zeros(xburn.shape[0], xburn.shape[1], self.output_dim, device=xburn.device)
            seq_len = xburn.shape[1]
            seq = torch.arange(-seq_len + 1, 1).unsqueeze(0).to(end_month.device)
            months = (end_month.view(-1, 1) + seq)%12
            embeddings = self.month_embeddings(months)
            embedded_months = combined = torch.cat((xburn, embeddings), dim=-1)
            return self.conv1d(embedded_months)


    @ignoreextraforward
    class Aggregator(nn.Module):
        def __init__(self, input1, input2, static,  output, burn_area_resolution_days=None):
            super(ModifiedRevnet.Aggregator, self).__init__()
            self.w1 = nn.Parameter(torch.randn(input1, output), requires_grad=True)
            self.w2 = nn.Parameter(torch.randn(input2, output), requires_grad=True)
            self.w3 = nn.Parameter(torch.randn(static, output), requires_grad=True)
            self.b = nn.Parameter(torch.zeros(output), requires_grad=True)
            self.burn_area_resolution_days = burn_area_resolution_days


        def forward(self, lstm_output, conv_output, x_s, month_days=None):
            d1 = lstm_output @ self.w1
            d2 = conv_output @ self.w2
            s = x_s @ self.w3
            batch_size, months, dimensions = d2.shape
            d2 = d2.reshape(-1, dimensions)
            if month_days is not None:
                repeats=month_days.reshape(-1)
            else:
                # Fixed repeat days
                if self.burn_area_resolution_days is None:
                    raise Exception("either burn_area_resolution_days should be present in the model or month_days parameter should be passed, bur")
                repeats = self.burn_area_resolution_days

            d2 = torch.repeat_interleave(d2, repeats=month_days.reshape(-1), dim=0)
            d2 = d2.reshape(batch_size, -1, dimensions)
            d2 = d2[:, -d1.shape[1]:, :]
            output = d1 + d2 + s[..., None, :] + self.b
            output = nn.GELU()(output)
            return output
        
class ModifiedRevnetV2(ModifiedRevnet):
    @ignoreextraforward
    class LSTMWrapper(nn.Module):
        def __init__(self, input_size, hidden_size, number_of_layers):
            super(ModifiedRevnetV2.LSTMWrapper, self).__init__()
            self.lstm = LSTM(input_size, hidden_size, num_layers=number_of_layers, batch_first=True)
        def forward(self, xburn):
            res, _ =  self.lstm(xburn)
            return res

    def __init__(self, cfg):
        super(ModifiedRevnetV2, self).__init__(cfg)
        del self.submodels['conv']
        input_size, hidden1, n_layers = cfg.as_dict()["burn_input_size"], cfg.as_dict()["burn_hidden_size2"], cfg.as_dict()["burn_n_layers"]
        self.submodels['conv'] = ModifiedRevnetV2.LSTMWrapper(input_size, hidden1, n_layers)

   

if __name__ == "__main__":
    from neuralhydrology.datasetzoo.camelsusburn import CamelsUSBurn
    from pathlib import Path
    import random
    cfg = Config(Path("notebooks/burndata/1_basin.yml"), dev_mode=True)
    # Add additional configuration
    dict_config = cfg.as_dict()
    dict_config.update({
        "daily_input_size":7, 
        "daily_hidden_size":20, 
        "burn_input_size":5,
        "burn_hidden_size1":4, 
        "burn_hidden_size2":3,
        "burn_kernel_size1":5, 
        "burn_kernel_size2":5,
        "daily_layers":2,
        # "ar_inputs":True,
        "cross_validation_stride":20, 
        "predict_last_n":50,
        "n_folds":5,
        "n_initial_points":5,
        "n_calls":60,
        "verbose":0,
        # "burn_area_resolution_days":30, 
        "train_basin_file": "notebooks/burndata/1_basin_partial.txt",
        "test_basin_file": "notebooks/burndata/1_basin_partial.txt",
        "validation_basin_file": "notebooks/burndata/1_basin_partial.txt",
        "data_dir":"data/CAMELS_US",
        "hidden_size":20, 
        "train_burn_start_dates":{"01013500":"1986-12"},
        "train_burn_end_dates":{"01013500":"2010-01"},
        "month_emb_dim":4,
        "model":"revnet",
        "dataset":"camels_us_burn",
        "hyperopt_checkpoints":"notebooks/burndata/runs/checkpoints.pkl"
        
        })
    cfg = Config(dict_config, dev_mode=True) # Update config
    dataset = CamelsUSBurn(cfg, is_train=True, period="train")
    dataset_indices_tests = [[random.randint(0, len(dataset)-1) for _ in range(cfg.batch_size)] for _ in range(100)]
    model = ModifiedRevnet(cfg)
    for dataset_indices in dataset_indices_tests:
        x = dataset.collate_fn([dataset[i] for i in dataset_indices])
        y = model(x)
    gh = 9

    

    