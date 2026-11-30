
import torch.nn as nn
import torch
import torch.nn.functional as F
# import torch._dynamo
#torch._dynamo.config.suppress_errors = True
from functools import partial
from neuralhydrology.modelzoo.arlstmutils import optimized_autoregressive_lstm

from torch.nn import LSTMCell


class AutoRegressiveCell(nn.Module):

    def __init__(self, num_layers, hidden_size, prediction_seq_length, input_size, ar_size):
        super(AutoRegressiveCell, self).__init__()
        self.lstm = nn.LSTM(input_size + ar_size, hidden_size, num_layers, batch_first=True)
        self.input_size = input_size
        self.ar_size = ar_size
        self.prediction_seq_length = prediction_seq_length
        self.layers = nn.ModuleList()
        for layer in range(num_layers):
            self.layers.append(LSTMCell(input_size + ar_size if layer == 0 else hidden_size, hidden_size, bias=True))
            state_dict = self.layers[-1].state_dict()
            for k in state_dict:
                state_dict[k] = self.lstm.state_dict()[f"{k}_l{layer}"]
            self.layers[-1].load_state_dict(state_dict)

    def _forward_all(self, x_input, h_, c_):
        (B, T, H) = x_input.shape
        input_all = torch.unbind(x_input, dim=1)
        h_all = []
        c_all = []
        for layer in range(len(self.layers)):
            h_0, c_0 = h_[layer], c_[layer]
            h_all.append([h_0])
            c_all.append([c_0])
            for t in range(T):
                (h_0, c_0) = self.layers[layer](input_all[t], (h_0, c_0))
                h_all[-1].append(h_0)
                c_all[-1].append(c_0)
            input_all = h_all[-1]
        return torch.stack([torch.stack(h_, dim=1) for h_ in h_all], dim=0), torch.stack([torch.stack(c_, dim=1) for c_ in c_all], dim=0)



    def forward(self, x_input, x_ar):
        if x_input.shape[:-1] != x_ar.shape[:-1] or x_input.shape[-1] != self.input_size or x_ar.shape[-1] != self.ar_size:
            raise ValueError("Mismatched shape")
        if x_ar.shape[1] < self.prediction_seq_length:
            raise ValueError("The sequence length muct be at least as long as prediction sequence length")
        batch_size = x_input.shape[0]
        full_input = torch.cat([x_input, x_ar], dim=-1)
        masked_input = F.pad(x_input[:, -self.prediction_seq_length:, :], (0, self.ar_size))
        _, (h_0, c_0) = self.lstm(full_input[:, :self.prediction_seq_length, :])
        (h_0_full, c_0_full) = self._forward_all(full_input[:, -self.prediction_seq_length:, :], h_0, c_0)
        x_0 = masked_input
        
        for layer in range(len(self.layers)):
            h_0, _ = self.layers[layer](x_0.reshape(batch_size * self.prediction_seq_length, -1), (h_0_full[layer, :, :-1, :].reshape(batch_size * self.prediction_seq_length, -1), c_0_full[layer, :, :-1, :].reshape(batch_size * self.prediction_seq_length, -1)))
            x_0 = h_0

        return x_0.reshape(batch_size, self.prediction_seq_length, -1), (h_0_full, c_0_full)
        
    
   


def _autoregressive_lstm(model, full_input, masked_input, h_0, c_0):
    """
     Run custom LSTM with autoregressive inputs with both full input and masked input
     given as inputs. State updates are always done with full input but the prediction
     is made using the previous state and the masked input at current time step

     Takes initial hidden and cell states as a parameter
    """
    weight_ih = [getattr(model.lstm, f"weight_ih_l{layer}") for layer in range(model.lstm.num_layers)]
    weight_hh = [getattr(model.lstm, f"weight_hh_l{layer}") for layer in range(model.lstm.num_layers)]
    bias_ih = [getattr(model.lstm, f"bias_ih_l{layer}") for layer in range(model.lstm.num_layers)]
    bias_hh = [getattr(model.lstm, f"bias_hh_l{layer}") for layer in range(model.lstm.num_layers)]
    return optimized_autoregressive_lstm(weight_ih, bias_ih, weight_hh, bias_hh, full_input, masked_input, h_0, c_0)


class CustomARLSTM(nn.Module):
    """
    Same as ARLSTM but made as a reusable component (not the full model)
    and optimized with fused kernels allowing multi time-step prediction 
    with greater efficiency
    """

    def __init__(self, input_size, ar_input_size, hidden_size, n_layers, prediction_seq_length):
        super(CustomARLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size + ar_input_size, hidden_size=hidden_size, num_layers=n_layers, batch_first=True)
        self.input_size = input_size
        self.ar_size = ar_input_size
        self.prediction_seq_length = prediction_seq_length
  
    def forward(self, x_d, x_r):
        # Run LSTM normally with normal inputs upto before prediction sequence
        if (x_d.shape[:2] != x_r.shape[:2]) :
            raise ValueError("Input shape mismatch between usual and autoregressive inputs")
        if  (x_r.shape[1] < self.prediction_seq_length):
            raise ValueError("Sequence length shorter than prediction length")
        if x_d.shape[-1] != self.input_size or x_r.shape[-1] != self.ar_size:
            raise ValueError("Shape mismatch")
        full_input = torch.concat((x_d, x_r), dim=-1)
        masked_input = F.pad(x_d[:, -self.prediction_seq_length:, :], (0, x_r.shape[-1]))
        if x_d.shape[1] > self.prediction_seq_length:
            (_, (h_0, c_0)) = self.lstm(full_input[:, :x_d.shape[1] - self.prediction_seq_length, :])
        else:
            (h_0, c_0) = (x_d.new_zeros(self.lstm.num_layers, x_d.shape[0], self.lstm.hidden_size), x_d.new_zeros(self.lstm.num_layers, x_d.shape[0], self.lstm.hidden_size))
    # In each subsequent timestep, make prediction on masked data while updating state with full data
        return _autoregressive_lstm(self, full_input[:, -self.prediction_seq_length:, :], masked_input, h_0, c_0)


if __name__ == "__main__":
    # I will benchmark the performce of these models
    import time
    batch_size = 250
    input_size = 30
    ar_size = 3
    hidden_size = 128
    input_len = 750
    prediction_len = 365
    n_layers = 3
    model = CustomARLSTM(input_size, ar_input_size=ar_size, hidden_size=hidden_size, n_layers=n_layers, prediction_seq_length=prediction_len)
    model = model.to('cuda')
    x_d = torch.rand(batch_size, input_len, input_size).to('cuda')
    x_r = torch.rand(batch_size, input_len, ar_size).to('cuda')
    x_full = torch.cat([x_d, x_r], dim=-1).to('cuda')

    # start = time.time_ns()
    # for _ in range(100):
    #     pred, (base_h, base_c) = model.lstm(x_full)
    # print(f"Base LSTM takes {(time.time_ns() - start)/1000000:.2f} for 100 runs")
    model1 = torch.compile(AutoRegressiveCell(n_layers, hidden_size, prediction_len, input_size, ar_size))
    model1.to('cuda')
    # copy parameters  
    start = time.time_ns()
    for _ in range(100):
        pred, (base_h, base_c) = model.lstm(x_full)
    print(f"Base LSTM takes {(time.time_ns() - start)/1000000:.2f} for 100 runs")
    start = time.time_ns()
    output, (h__, c__) = model1(x_d, x_r)
    print(f"LSTM cell based method single run {(time.time_ns() - start)/1000000} for one run")
    start = time.time_ns()
    for _ in range(100):
        output, (h__, c__) = model1(x_d, x_r)
    print(f"LSTM cell based method single run {(time.time_ns() - start)/1000000} for 100 runs")
    start = time.time_ns()
    # pred, (model_h, model_c) = model(x_d, x_r)
    # print(f"Optimized LSTM takes {(time.time_ns() - start)/1000000:.2f} for single run")
    # start = time.time_ns()
    # for _ in range(100):
    #     pred = model(x_d, x_r)
    # print(f"Optimized LSTM takes {(time.time_ns() - start)/1000000:.2f} for 100 runs")
    # start = time.time_ns()
    # for _ in range(100):
    #     pred = model(x_d[:, :prediction_len, :], x_r[:, :prediction_len, :])
    # print(f"Optimized LSTM with sequence length same as prediction length takes {(time.time_ns() - start)/1000000:.2f}")
    # # redoing
    # start = time.time_ns()
    # for _ in range(100):
    #     pred = model(x_d, x_r)
    # print(f"Optimized LSTM takes {(time.time_ns() - start)/1000000:.2f} for 100 runs the second time")
    # start = time.time_ns()
    # for _ in range(100):
    #     pred = model(x_d[:, :prediction_len, :], x_r[:, :prediction_len, :])
    # print(f"Optimized LSTM with sequence length same as prediction length takes {(time.time_ns() - start)/1000000:.2f} the second time")
