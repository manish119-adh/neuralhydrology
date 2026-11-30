import torch
import torch.nn as nn
from torch.utils.cpp_extension import load
import os

cuda_src_dir = os.path.dirname(os.path.abspath(__file__))
custom_lstm_backend = load(
    name="custom_lstm_backend",
    sources=[os.path.join(cuda_src_dir, "lstm_ml_binding.cpp"), os.path.join(cuda_src_dir, "lstm_ml_kernel.cu")],
    verbose=True
)

class MaskedLSTMAutogradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_precomputed, w_ih, b_ih, w_hh, b_hh, num_layers):
        # Run forward CUDA Kernel
        h_all, c_all = custom_lstm_backend.forward(
            x_precomputed, w_ih, b_ih, w_hh, b_hh, num_layers
        )
        
        # Save structural tensors required for backprop math execution
        ctx.save_for_backward(x_precomputed, w_ih, b_ih, w_hh, b_hh, h_all, c_all)
        ctx.num_layers = num_layers
        
        return h_all, c_all

    @staticmethod
    def backward(ctx, grad_h_all, grad_c_all):
        # Retrieve forward pass variables from context cache
        x_precomputed, w_ih, b_ih, w_hh, b_hh, h_all, c_all = ctx.saved_tensors
        
        # Allocate gradient storage containers
        grad_x_precomputed = torch.zeros_like(x_precomputed)
        grad_w_ih = torch.zeros_like(w_ih)
        grad_b_ih = torch.zeros_like(b_ih)
        grad_w_hh = torch.zeros_like(w_hh)
        grad_b_hh = torch.zeros_like(b_hh)

        # Fire off your custom backward CUDA kernel
        custom_lstm_backend.backward(
            x_precomputed, w_ih, w_hh, h_all, c_all, 
            grad_h_all.contiguous(), # Incoming gradient matrix from loss
            grad_x_precomputed, grad_w_ih, grad_b_ih, grad_w_hh, grad_b_hh,
            ctx.num_layers
        )

        # Return gradients matching forward arguments sequence
        # (num_layers parameter gets None since it doesn't take gradients)
        return grad_x_precomputed, grad_w_ih, grad_b_ih, grad_w_hh, grad_b_hh, None/bsuhome/manishadhikari/goodfire/practice-neural-hydrology/neuralhydrology/neuralhydrology/modelzoo/__pycache__