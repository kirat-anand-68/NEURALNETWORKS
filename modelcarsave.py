import os
import pandas as pd
import torch
from torch import nn
X_mean=torch.load("./model/X_mean.pt",weights_only=True)
X_std=torch.load("./model/X_std.pt",weights_only=True)
y_mean=torch.load("./model/y_mean.pt",weights_only=True)
y_std=torch.load("./model/y_std.pt",weights_only=True)

# print(X_mean)
model=nn.Linear(2,1)
model.load_state_dict(
    torch.load("./model/model.pt",weights_only=True)
)
model.eval()

X_data=torch.tensor([
    [5,10000],
    [14,37282.2715342]
],dtype=torch.float32)
with torch.no_grad():
    prediction=model((X_data-X_mean)/X_std)
    print(prediction *y_std+y_mean)