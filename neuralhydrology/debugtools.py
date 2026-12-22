import sys
import torch

def single_point_inspect(model_file, data_file):
    """
    This file is to inspect a single problematic data point on a saved model
    It is to recreate a run that leads to problematic results (e.g nan loss)
    """
    model = torch.load(model_file, weights_only=False)
    data = torch.load(data_file, weights_only=False)
    return model(data)




if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Usage debugtools [commans] args")
    if sys.argv[1] == "inspectsingle":
        if len(sys.argv) < 4:
            print("Usage debugtools inspectsingle modelfile datafile")
        single_point_inspect(sys.argv[2], sys.argv[3])