import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
import sys
from trainneuroncars import loss_fn

df=pd.read_csv("C:/Users/Kirat/OneDrive/Desktop/student_exam_data.csv")
# print(df.head())

# plt.scatter(df['Study Hours'], df['Previous Exam Score'],c=df['Pass/Fail'])
# plt.show()
#developing a neuron
X=torch.tensor(
    df[['Study Hours','Previous Exam Score']].values,dtype=torch.float32

)
# print(X.shape)
y=torch.tensor(df["Pass/Fail"], dtype=torch.float32)\
    .reshape((-1,1))

hidden_model=nn.Linear(2,10)
output_model=nn.Linear(10,1)
loss_fn=torch.nn.BCEWithLogitsLoss()
parameters=print(list(hidden_model.parameters())+list(output_model.parameters()))

optimizer=torch.optim.SGD(parameters(),lr=0.005)

for i in range(0,100000):
    optimizer.zero_grad()
    outputs=model(X)
    loss=loss_fn(outputs,y)
    loss.backward()
    optimizer.step()

    if i%10000==0:
        print(loss)
model.eval()
with torch.no_grad():
    y_pred=nn.functional.sigmoid(model(X))>0.5
    y_pred_correct=y_pred.type(torch.float32)==y
    print(y_pred_correct.type(torch.float32)==y)

