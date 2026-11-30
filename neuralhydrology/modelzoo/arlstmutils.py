import torch
import torch.nn.functional as F

torch.set_float32_matmul_precision('high')

def _lstm_cell(weight_ih, bias_ih, weight_hh, bias_hh, h_state, c_state, x_i):
    """
    Inductor-friendly LSTM cell. 
    h_state and c_state should be passed as tuples/lists of tensors (one per layer),
    NOT as a single stacked tensor.
    """
    h_next = []
    c_next = []
    
    for i in range(len(weight_ih)):
        gates = F.linear(x_i, weight_ih[i], bias_ih[i]) + F.linear(h_state[i], weight_hh[i], bias_hh[i])
        i_, f_, g_, o_ = gates.chunk(4, dim=-1)
        
        i_ = torch.sigmoid(i_)
        f_ = torch.sigmoid(f_)
        g_ = torch.tanh(g_)
        o_ = torch.sigmoid(o_)
        
        # Functional updates instead of in-place c_1[i] = ...
        c_i = f_ * c_state[i] + i_ * g_
        h_i = o_ * torch.tanh(c_i)
        
        h_next.append(h_i)
        c_next.append(c_i)
        x_i = h_i
        
    return tuple(h_next), tuple(c_next)

# Drop fullgraph=True if your sequence length changes between batches, 
# otherwise you will trigger a full recompilation every time it changes.
@torch.compile
def optimized_autoregressive_lstm(weight_ih, bias_ih, weight_hh, bias_hh, full_input, masked_input, h_0, c_0):
    outputs = []
    
    # Unbind states into tuples so the compiler can trace independent layer paths
    # Assuming h_0, c_0 are shaped (num_layers, batch, hidden)
    h_state = torch.unbind(h_0, dim=0) 
    c_state = torch.unbind(c_0, dim=0)

    seq_len = full_input.size(1)
    for i in range(seq_len):
        # Predict
        h_pred, _ = _lstm_cell(weight_ih, bias_ih, weight_hh, bias_hh, h_state, c_state, masked_input[:, i, :])
        outputs.append(h_pred[-1])
        
        # Update
        h_state, c_state = _lstm_cell(weight_ih, bias_ih, weight_hh, bias_hh, h_state, c_state, full_input[:, i, :])
        
    # Stack outputs functionally at the very end
    output = torch.stack(outputs, dim=1)
    
    # Re-stack states to match original PyTorch LSTM output shapes
    return output, (torch.stack(h_state, dim=0), torch.stack(c_state, dim=0))