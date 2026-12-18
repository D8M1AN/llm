import numpy as np
import torch
from model_creation.model_skeleton_v1 import Model

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")


params = {
    'input_lens': 50,
    'embedding': 10,
    'n_layers':12,
    'dropout': 10
}


model = Model()

model.init_model(params=params)

