from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load
import os

cuda_src_dir = str(Path(os.path.abspath(__file__)).parent.parent.parent / "native")
custom_lstm_ml = load(
    name="custom_lstm_ml",
    sources=[os.path.join(cuda_src_dir, "lstm_ml_binding.cpp"), os.path.join(cuda_src_dir, "lstm_ml_kernel.cu")],
    verbose=True
)




class FullBiasedStateLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.weight_ih_all = nn.ParameterList()
        self.weight_hh_all = nn.ParameterList()
        self.bias_ih_all = nn.ParameterList()
        self.bias_hh_all = nn.ParameterList()

        for l in range(num_layers):
            cur_in = input_size if l == 0 else hidden_size
            self.weight_ih_all.append(nn.Parameter(torch.randn(4 * hidden_size, cur_in)))
            self.weight_hh_all.append(nn.Parameter(torch.randn(4 * hidden_size, hidden_size)))
            self.bias_ih_all.append(nn.Parameter(torch.randn(4 * hidden_size)))
            self.bias_hh_all.append(nn.Parameter(torch.randn(4 * hidden_size)))

    def forward(self, x):
        # x shape: [Time, Batch, Input_Size]
        T, B, _ = x.size()
        
        # 1. Globally precompute ONLY Layer 0 input projections
        L0_precomputed = torch.matmul(x, self.weight_ih_all[0].t()) + self.bias_ih_all[0]
        
        # 2. Stack weights for remaining parameters so they are clean tensors for CUDA
        # For W_ih and b_ih, layer 0 slots will be present but ignored by the kernel 
        # to preserve easy multi-layer matrix indexing [L, 4*H, H]
        W_ih_tensor = torch.stack([w for w in self.weight_ih_all]).contiguous()
        b_ih_tensor = torch.stack([b for b in self.bias_ih_all]).contiguous()
        W_hh_tensor = torch.stack([w for w in self.weight_hh_all]).contiguous()
        b_hh_tensor = torch.stack([b for b in self.bias_hh_all]).contiguous()

        # 3. Drop into CUDA where the time/layer causal loop executes correctly
        h_all, c_all = custom_lstm_ml.forward(
            L0_precomputed.contiguous(),
            W_ih_tensor,
            b_ih_tensor,
            W_hh_tensor,
            b_hh_tensor,
            self.num_layers
        )

        return h_all, c_all

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 3 layers, Time 10, Batch 2, Hidden Dim 32
    model = FullBiasedStateLSTM(input_size=16, hidden_size=32, num_layers=3).to(device)
    dummy_x = torch.randn(10, 2, 16, device=device)
    
    h_states, c_states = model(dummy_x)
    
    print("--- Fixed Multi-Layer Execution Completed ---")
    print(f"Full Hidden Tensor Shape [L, T, B, H]: {list(h_states.shape)}")
    print(f"Full Cell Tensor Shape   [L, T, B, H]: {list(c_states.shape)}")



