
import torch.nn as nn
import torch
import torch.nn.functional as F
import random
import time
class LongARLSTM(nn.Module):

    def __init__(self, n_layers, input_size, ar_size, hidden_size, pred_len, droput=0, debug=False):
        super(LongARLSTM, self).__init__()
        self.lstms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.ar_size = ar_size
        self.pred_len = pred_len
        self.debug = debug
        for layer in range(n_layers):
            self.lstms.append(nn.LSTM(input_size + ar_size if layer==0 else hidden_size, hidden_size, batch_first=True))
            if layer < n_layers - 1:
                self.dropouts.append(nn.Dropout(droput))
        # Create a n_layer LSTM model which shares parameters with my multiple layers
        self.common_lstm = nn.LSTM(input_size + ar_size, hidden_size, num_layers=n_layers, dropout=droput, batch_first=True)
        for l, layer in enumerate(self.lstms):
            for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                setattr(
                    self.common_lstm,
                    f"{name}_l{l}",
                    getattr(layer, f"{name}_l0")
                )

    

    def _reconstruct_cell(self, layer, h_0, x_0, h_1):
        """
            h_0: previous hidden state
            x_0: input at the current time step
            h_1: current hidden state
        """
        H = self.hidden_size
        # Block gradients through reconstructed cell state
        with torch.no_grad():
            gates = (
                F.linear(x_0, layer.weight_ih_l0, layer.bias_ih_l0)
                + F.linear(h_0, layer.weight_hh_l0, layer.bias_hh_l0)
            )
            # PyTorch gate ordering: input, forget, cell, output
            o = torch.sigmoid(gates[..., 3 * H:4 * H])
            eps = torch.finfo(o.dtype).eps
            ratio = h_1 / (o+eps)
            # Protect against floating-point rounding outside (-1, 1).
            eps = torch.finfo(ratio.dtype).eps
            ratio = ratio.clamp(-1 + eps, 1 - eps)
            c_1 = torch.atanh(ratio)
        return c_1

    

    def forward(self, x_d, x_r):
        if x_d.ndim != 3 or x_r.ndim != 3 or x_d.shape[:-1] != x_r.shape[:-1] or x_d.shape[-1] != self.input_size or x_r.shape[-1] != self.ar_size:
            raise ValueError(f"Invalid tensor shape or shape mismatch {tuple(x_d.shape)} {tuple(x_r.shape)}")
        if x_d.shape[1] < self.pred_len:
            raise ValueError("The time steps in input must be at least as long as prediction length")
        B, T, _ = x_d.shape
        full_input = torch.concat([x_d, x_r], dim=-1)
        masked_input = F.pad(x_d[:, -self.pred_len:, :], (0, self.ar_size)) # masked input
        if self.debug:
            x_pred_ = masked_input
        out__, h__, c__ = [], [], []       
        c_reconstructed = []
        total_mean_errors = 0
        max_error = 0
        for i, layer in enumerate(self.lstms):
            out, (h_, c_) = layer(full_input)
            h_prev = F.pad(out[:, :-1, :], (0, 0, 1, 0))
            h__.append(h_)
            c__.append(c_)
            out__.append(out)
            c_full = self._reconstruct_cell(layer, h_prev, full_input, out)
            c_reconstructed.append(c_full)
            # testing reconstructed cell states
            # TODO REMOVE TESTING CODE
            if self.debug:
                c_prev = F.pad(c_full[:, :-1, :], (0, 0, 1, 0))
                h_seed = h_prev[:, -self.pred_len:, :]
                c_seed = c_prev[:, -self.pred_len:, :]
                x_flat = x_pred_.reshape(B * self.pred_len, 1, -1)
                h_flat = h_seed.reshape(1, B * self.pred_len, self.hidden_size)
                c_flat = c_seed.reshape(1, B * self.pred_len, self.hidden_size)
                pred_out, _ = layer(x_flat,(h_flat, c_flat))
                x_pred_ = pred_out.reshape(
                    B, self.pred_len, self.hidden_size
                )
                selected_indices = sorted(random.sample(range(T), min(T, 150)))
                idx = torch.tensor(selected_indices, device=full_input.device)
                with torch.no_grad():
                    tested_c = torch.stack([layer(full_input[:, :ind + 1, :])[1][1][0] for ind in selected_indices], dim=1)
                    sample_reconstructed_c = c_full.index_select(1, idx)
                    reconstruction_errors = torch.abs(tested_c - sample_reconstructed_c)
                    x_full_flat = full_input.index_select(1, idx).reshape(B * len(selected_indices), 1, -1)
                    c_prev_flat = c_prev.index_select(1, idx).reshape(1, B * len(selected_indices), self.hidden_size)
                    h_prev_flat = h_prev.index_select(1, idx).reshape(1, B * len(selected_indices), self.hidden_size)
                    output_reconstruction, _ = layer(x_full_flat,(h_prev_flat, c_prev_flat))
                    out_reconstructed = output_reconstruction.reshape(B, len(selected_indices), self.hidden_size)
                    out_selected = out.index_select(1, idx)
                    std_out = out.std(dim=(0,1), correction=0)
                    prediction_error = torch.abs(out_reconstructed - out_selected)/(std_out + torch.finfo(std_out.dtype).eps)
                    max_error = max(max_error, reconstruction_errors.max().item())
                    total_mean_errors += reconstruction_errors.mean().item()
                    if i == len(self.lstms) - 1:
                        max_prediction_error =  prediction_error.max().item()
                        mean_prediction_error =  prediction_error.mean().item()
                        per_dim_mean_prediction_errors = (prediction_error.mean(dim=(0, 1)))
                        per_dim_max_prediction_errors = (prediction_error.amax(dim=(0, 1)))

            if i < len(self.lstms) - 1:
                full_input = self.dropouts[i](out)
                if self.debug:
                    x_pred_ = self.dropouts[i](x_pred_)
        # Try different prediction path using common LSTM and make sure predictions are equivalent when dropout is 0
        c_full = torch.stack(c_reconstructed, dim=0)
        h_full = torch.stack(out__, dim=0)
        c_prev = F.pad(c_full[..., :-1, :], (0, 0, 1, 0))
        h_prev = F.pad(h_full[..., :-1, :], (0, 0, 1, 0))
        c_prev_flat = c_prev[..., -self.pred_len:, :].reshape(len(self.lstms), B * self.pred_len, -1)
        h_prev_flat = h_prev[..., -self.pred_len:, :].reshape(len(self.lstms), B * self.pred_len, -1)
        masked_input_flat = masked_input.reshape(B * self.pred_len, 1, -1)
        x_pred, _ = self.common_lstm(masked_input_flat, (h_prev_flat, c_prev_flat))
        x_pred = x_pred.reshape(B, self.pred_len, -1)
        
        if self.debug:
            print(f"mean reconstruction error {total_mean_errors/len(self.lstms)} max reconstruction error {max_error}")
            print(f"mean prediction equivalence error {mean_prediction_error} stds. max prediction equivalence error {max_prediction_error} stds")
            print(f"Per dimension prediction equivalence error mean {[d.item() for d in (per_dim_mean_prediction_errors)]} max {[d.item() for d in (per_dim_max_prediction_errors)]}")
        return x_pred, (torch.cat(h__, dim=0), torch.cat(c__, dim=0))
        

if __name__ == "__main__":
    import sys
    batch_size = 250
    input_size = 30
    ar_size = 3
    hidden_size = 128
    input_len = 750
    prediction_len = 365
    n_layers = 3
    x_d = torch.rand(batch_size, input_len, input_size).to('cuda')
    x_r = torch.rand(batch_size, input_len, ar_size).to('cuda')
    x_full = torch.cat([x_d, x_r], dim=-1).to('cuda')
    # start = time.time_ns()
    # for _ in range(100):
    #     pred, (base_h, base_c) = model.lstm(x_full)
    # print(f"Base LSTM takes {(time.time_ns() - start)/1000000:.2f} for 100 runs")
    debug=False
    if len(sys.argv) > 1 and sys.argv[1].strip() == "debug":
        debug = True
    model1 = LongARLSTM(n_layers, input_size, ar_size, hidden_size, prediction_len, debug=debug)
    model1.to('cuda')
    baselstm = nn.LSTM(input_size + ar_size, hidden_size, n_layers, batch_first=True).to('cuda')
    # copy parameters  
    start = time.time_ns()
    for _ in range(100):
        pred, (base_h, base_c) = baselstm(x_full)
           
    print(f"Base LSTM takes {(time.time_ns() - start)/1000000:.2f} for 100 runs")
    start = time.time_ns()
    output, (h__, c__) = model1(x_d, x_r)
    print(f"ARL LSTM reconstruction based method {(time.time_ns() - start)/1000000} for one run")
    start = time.time_ns()
    output, (h__, c__) = model1(x_d, x_r)
    print(f"ARL LSTM reconstruction based method {(time.time_ns() - start)/1000000} for second run")
    start = time.time_ns()
    for i in range(100):  
        output, (h__, c__) = model1(x_d, x_r)
    print(f"ARL LSTM cell reconstruction based method {(time.time_ns() - start)/1000000} for of 100 runs")


        
        
