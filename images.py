import torch
import sys
from torch import nn
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
from torchvision.transforms import ToTensor
import torch.nn.functional as F
import numpy as np
import pandas as pd
mnist_train=datasets.MNIST(root='./data',download=True,train=True,transform=ToTensor())
# import matplotlib.pyplot as plt
#
# image, label = mnist_train[0]
#
# plt.imshow(image, cmap='gray')
# plt.title(f"Label: {label}")
# plt.axis('off')
# plt.show()
mnist_test=datasets.MNIST(root='./data', download=True,train=False,transform=ToTensor())

# print(mnist_train[0])

train_dataloader=DataLoader(mnist_train,batch_size=32,shuffle=True)
test_dataloader=DataLoader(mnist_test,batch_size=32,shuffle=True)

# for X,y in train_dataloader:
#     print(X.shape)
#     print(y.shape)
#     break

model=nn.Sequential(
    nn.Linear(784,100),
    nn.ReLU(),
    nn.Linear(100,50),
    nn.ReLU(),
    nn.Linear(50,50),
    nn.ReLU(),
    nn.Linear(50,10)
)

loss_fn=torch.nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(), lr=0.001)

for i in range(0,10):

    loss_sum=0
    for X,y in train_dataloader:
        X=X.reshape((-1,784))
        # y=(y==0).type(torch.float32).reshape((-1,1))
        # y=F.one_hot(y,num_classes=10).type(torch.float32)
        # sys.exit()

        optimizer.zero_grad()
        outputs=model(X)
        loss=loss_fn(outputs,y)
        loss.backward()
        optimizer.step()

        loss_sum+=loss.item()
    print(loss_sum)
#
model.eval()
with torch.no_grad():
    accurate = 0
    total = 0

    for X, y in test_dataloader:
        X = X.reshape(-1,784)

        outputs = nn.functional.softmax(model(X),dim=1)
        # preds = outputs.argmax(dim=1)
        #
        # accurate += (preds == y).sum().item()
        # total += y.size(0)
        correct_pred=(y == outputs.max(dim=1).indices)
        total+=correct_pred.size(0)
        accurate+=correct_pred.type(torch.int).sum().item()

    print("Accuracy:", accurate / total)
