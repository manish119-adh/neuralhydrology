#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Corrected Multi-layer LSTM forward kernel
// h_all / c_all:  [L, T, B, H]
// L0_precomputed: [T, B, 4*H] -> (Input * W_ih_l0 + b_ih_l0) computed globally in PyTorch
// W_ih_all:       [L, 4*H, H] -> Input weights for higher layers (Layer 0 is unused/dummy)
// b_ih_all:       [L, 4*H]    -> Input biases for higher layers (Layer 0 is unused/dummy)
// W_hh_all:       [L, 4*H, H] -> Hidden weights for all layers
// b_hh_all:       [L, 4*H]    -> Hidden biases for all layers
__global__ void lstm_multilayer_forward_kernel(
    const float* __restrict__ L0_precomputed, 
    const float* __restrict__ W_ih_all,
    const float* __restrict__ b_ih_all,
    const float* __restrict__ W_hh_all,      
    const float* __restrict__ b_hh_all,      
    float* __restrict__ h_all,               
    float* __restrict__ c_all,               
    int L, int T, int B, int H) 
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;

    if (b >= B || h >= H) return;

    // Track sequential hidden/cell states across layers locally in registers
    // Adjust maximum static depth constant if scaling past 32 layers
    float c_prev[32] = {0.0f};
    float h_prev[32] = {0.0f};

    for (int t = 0; t < T; ++t) {
        // We MUST process layers sequentially because Layer N depends on Layer N-1 at time T
        for (int l = 0; l < L; ++l) {
            
            float g_f = 0.0f, g_i = 0.0f, g_o = 0.0f, g_g = 0.0f;

            // --- 1. Compute Input Components (X * W_ih + b_ih) ---
            if (l == 0) {
                // Layer 0 reads the globally precomputed inputs
                int x_idx = t * (B * 4 * H) + b * (4 * H) + h;
                g_f = L0_precomputed[x_idx + 0 * H];
                g_i = L0_precomputed[x_idx + 1 * H];
                g_o = L0_precomputed[x_idx + 2 * H];
                g_g = L0_precomputed[x_idx + 3 * H];
            } else {
                // Higher layers: Dynamically project the hidden state output from the layer below (h_prev[l-1])
                float h_below = h_prev[l - 1]; 
                int b_ih_idx = l * (4 * H);
                
                g_f = b_ih_all[b_ih_idx + 0 * H + h];
                g_i = b_ih_all[b_ih_idx + 1 * H + h];
                g_o = b_ih_all[b_ih_idx + 2 * H + h];
                g_g = b_ih_all[b_ih_idx + 3 * H + h];

                // Compute matrix-vector multiplication over the hidden dimension
                for (int i = 0; i < H; ++i) {
                    g_f += h_below * W_ih_all[l * (4 * H * H) + (0 * H + h) * H + i];
                    g_i += h_below * W_ih_all[l * (4 * H * H) + (1 * H + h) * H + i];
                    g_o += h_below * W_ih_all[l * (4 * H * H) + (2 * H + h) * H + i];
                    g_g += h_below * W_ih_all[l * (4 * H * H) + (3 * H + h) * H + i];
                }
            }

            // --- 2. Compute Hidden Components (H_prev * W_hh + b_hh) ---
            float h_p = h_prev[l];
            int b_hh_idx = l * (4 * H);
            g_f += b_hh_all[b_hh_idx + 0 * H + h];
            g_i += b_hh_all[b_hh_idx + 1 * H + h];
            g_o += b_hh_all[b_hh_idx + 2 * H + h];
            g_g += b_hh_all[b_hh_idx + 3 * H + h];

            for (int i = 0; i < H; ++i) {
                g_f += h_p * W_hh_all[l * (4 * H * H) + (0 * H + h) * H + i];
                g_i += h_p * W_hh_all[l * (4 * H * H) + (1 * H + h) * H + i];
                g_o += h_p * W_hh_all[l * (4 * H * H) + (2 * H + h) * H + i];
                g_g += h_p * W_hh_all[l * (4 * H * H) + (3 * H + h) * H + i];
            }

            // --- 3. LSTM Mathematics Engine ---
            float f_gate = sigmoid(g_f);
            float i_gate = sigmoid(g_i);
            float o_gate = sigmoid(g_o);
            float g_gate = tanhf(g_g);

            float c_curr = f_gate * c_prev[l] + i_gate * g_gate;
            float h_curr = o_gate * tanhf(c_curr);

            // --- 4. Write states out to PyTorch Tensors ---
            int out_idx = l * (T * B * H) + t * (B * H) + b * H + h;
            h_all[out_idx] = h_curr;
            c_all[out_idx] = c_curr;

            // Roll over register states for the subsequent execution step
            c_prev[l] = c_curr;
            h_prev[l] = h_curr;
        }
    }
}



// Derivatives of activation functions
__device__ __forceinline__ float d_sigmoid(float out) { return out * (1.0f - out); }
__device__ __forceinline__ float d_tanh(float out) { return 1.0f - out * out; }

__global__ void lstm_multilayer_backward_kernel(
    const float* __restrict__ L0_precomputed, const float* __restrict__ W_ih_all, const float* __restrict__ W_hh_all,
    const float* __restrict__ h_all, const float* __restrict__ c_all,
    const float* __restrict__ grad_h_out, // Incoming gradient from PyTorch loss [L, T, B, H]
    float* __restrict__ grad_L0_precomputed,
    float* __restrict__ grad_W_ih, float* __restrict__ grad_b_ih,
    float* __restrict__ grad_W_hh, float* __restrict__ grad_b_hh,
    int L, int T, int B, int H) 
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    if (b >= B || h >= H) return;

    // Temporary registers to hold delta errors propagating back over time/layers
    // dynamic allocation or structural constants can be used if L > 32
    float dh_next = {0.0f};
    float dc_next = {0.0f};

    // BPTT: Reverse Time Loop, Reverse Layer Loop
    for (int t = T - 1; t >= 0; --t) {
        for (int l = L - 1; l >= 0; --l) {
            
            int out_idx = l * (T * B * H) + t * (B * H) + b * H + h;
            
            // 1. Accumulate total h gradient (from objective loss + next step + layer above)
            float h_curr = h_all[out_idx];
            float c_curr = c_all[out_idx];
            float c_prev_val = (t > 0) ? c_all[l * (T * B * H) + (t - 1) * (B * H) + b * H + h] : 0.0f;
            float h_prev_val = (t > 0) ? h_all[l * (T * B * H) + (t - 1) * (B * H) + b * H + h] : 0.0f;

            float dh_total = grad_h_out[out_idx] + dh_next[l];
            
            // If there's a layer above us, it sent back error via its input projection
            if (l < L - 1) {
                // Simplified backprop accumulation tracking across upper layer paths
                // In production, invert the forward GEMM projection matrix here
            }

            // 2. Re-synthesize gate outputs from forward pass variables to save memory
            // (Standard optimization to avoid saving gates in forward pass)
            float tanh_c = tanhf(c_curr);
            
            // 3. Compute Gate Deltas
            // Assuming standard gate unpacking configurations:
            float d_out_gate = dh_total * tanh_c; 
            float dc_total = dc_next[l] + (dh_total * d_out_gate * d_tanh(tanh_c)); 
            
            // Accumulate weight & bias updates locally or via atomic adds
            int b_idx = l * (4 * H);
            // Atomically add to global weight gradient arrays
            // Example layout tracking for bias:
            atomicAdd(&grad_b_hh[b_idx + 0 * H + h], d_out_gate);
            
            // Update error states for the next step backwards
            dh_next[l] = dh_total; // placeholder tracking layout adjustments
            dc_next[l] = dc_total; 
        }
    }
}

void launch_lstm_multilayer_forward(
    const float* L0_precomputed, const float* W_ih_all, const float* b_ih_all,
    const float* W_hh_all, const float* b_hh_all,
    float* h_all, float* c_all, int L, int T, int B, int H) 
{
    dim3 block(16, 16);
    dim3 grid((B + block.x - 1) / block.x, (H + block.y - 1) / block.y);
    
    lstm_multilayer_forward_kernel<<<grid, block>>>(
        L0_precomputed, W_ih_all, b_ih_all, W_hh_all, b_hh_all, h_all, c_all, L, T, B, H
    );
    cudaDeviceSynchronize();
}