import pandas as pd
import numpy as np
import torch
from torch import nn
import sys
import matplotlib.pyplot as plt
import os

df=pd.read_csv("C:/Users/Kirat/OneDrive/Desktop/used_cars.csv")
age=df["model_year"].max()-df["model_year"]

milage=df["milage"]

milage = milage.str.replace(",", "", regex=False)
milage = milage.str.replace("mi.", "", regex=False)
milage = pd.to_numeric(milage, errors='coerce')
milage=milage.astype(int)

price=df["price"]

price = price.str.replace("$", "", regex=False)
price = price.str.replace(",", "", regex=False)   # ⭐ THIS WAS MISSING
price = pd.to_numeric(price, errors='coerce')     # safer than astype(int)
price=price.astype(int)

if not os.path.isdir("./model"):
    os.mkdir("./model")
#torch creating teh X and the y data
X=torch.column_stack([
    torch.tensor(age,dtype=torch.float32),
    torch.tensor(milage,dtype=torch.float32)
])
X_mean=X.mean(axis=0) # column level mean
X_std=X.std(axis=0)
torch.save(X_mean,"./model/X_mean.pt")
torch.save(X_std,"./model/X_std.pt")

X=(X-X_mean)/X_std

# print(age)
# print(price)
# print(milage)

y=torch.tensor(price,dtype=torch.float32).reshape((-1,1))
y_mean=y.mean()
y_std=y.std()
torch.save(y_mean,"./model/y_mean.pt")
torch.save(y_std,"./model/y_std.pt")
y=(y-y_mean)/y_std
# sys.exit()

model=nn.Linear(2,1)
loss_fn=torch.nn.MSELoss()
optimizer=torch.optim.SGD(model.parameters(),lr=0.001)
# losses=[]
for i in range(0,2500):
    optimizer.zero_grad()
    outputs=model(X)
    loss=loss_fn(outputs,y)
    loss.backward()
    optimizer.step()

    # losses.append(loss.item())
    # if i % 100 == 0:
    #     print(loss.item())
    # # if i % 100==0:
    #     print(model.bias)
    #     print(model.weight)
# plt.plot(losses)
# plt.show()
# X_data=torch.tensor([
#     [5,10000],
#     [14,37282.2715342]
# ],dtype=torch.float32)
# prediction=model((X_data-X_mean)/X_std)
# print(prediction *y_std+y_mean)
torch.save(model.state_dict(),"./model/model.pt")