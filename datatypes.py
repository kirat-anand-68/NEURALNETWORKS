# floating for the deeplearning tasks
#integers for categorical data and indices
#booleans mask or logical operations
#complex number advanced computation
# from markdown_it.rules_core import inline
import matplotlib.pyplot as plt
import torch
from torch import nn

print(nn.functional.sigmoid(torch.tensor([-1,2,3])))


X=torch.arange(-5,5,step=0.1)
# print(X)
y=nn.functional.sigmoid(X)
print(plt.plot(X,y))
plt.show()