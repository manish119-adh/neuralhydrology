#include <torch/extension.h>
#include <vector>

void launch_lstm_multilayer_forward(
    const float* L0_precomputed, const float* W_ih_all, const float* b_ih_all,
    const float* W_hh_all, const float* b_hh_all,
    float* h_all, float* c_all, int L, int T, int B, int H);

std::vector<torch::Tensor> lstm_multilayer_forward(
    torch::Tensor L0_precomputed, 
    torch::Tensor W_ih_all,
    torch::Tensor b_ih_all,
    torch::Tensor W_hh_all,      
    torch::Tensor b_hh_all,      
    int layers) {
    
    auto L = layers;
    auto T = L0_precomputed.size(0);
    auto B = L0_precomputed.size(1);
    auto H = L0_precomputed.size(2) / 4;

    auto h_all = torch::zeros({L, T, B, H}, L0_precomputed.options());
    auto c_all = torch::zeros({L, T, B, H}, L0_precomputed.options());

    launch_lstm_multilayer_forward(
        L0_precomputed.data_ptr<float>(),
        W_ih_all.data_ptr<float>(),
        b_ih_all.data_ptr<float>(),
        W_hh_all.data_ptr<float>(),
        b_hh_all.data_ptr<float>(),
        h_all.data_ptr<float>(),
        c_all.data_ptr<float>(),
        L, T, B, H
    );

    return {h_all, c_all};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &lstm_multilayer_forward, "Fixed Multi-layer LSTM Forward Kernel");
}