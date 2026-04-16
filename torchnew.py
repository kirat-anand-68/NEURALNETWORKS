import torch
import torch.nn as nn
import torch.optim as optim

# functional API

class SimpleNN(nn.Module):
## defining teh components if the neural network
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNN, self).__init__()

        self.fc1=nn.Linear(input_size,hidden_size)
        self.relu=nn.ReLU()
        self.fc2=nn.Linear(hidden_size,output_size)

    def forward(self,x):
        x=self.fc1(x)
        x=self.relu(x)
        x=self.fc2(x)
        return x

## SEQUENTIAL API
# import torch.nn as nn
# import torch.optim as optim


# functional API

# class SimpleNNSequential(nn.Module):
#     ## defining teh components if the neural network
#     def __init__(self, input_size, hidden_size, output_size):
#         super(SimpleNNSequential, self).__init__()
#
#         self.network=nn.Sequential(
#             nn.Linear(input_size,hidden_size),
#             nn.ReLU(),
#             nn.Linear(hidden_size,output_size),
#         )
#
#     def forward(self, x):
#         x=self.network(x)
#
#         return self.network(x)

#TRAINIG THE DUMMY DATA

model_func=SimpleNN(input_size=4,hidden_size=8,output_size=3)
print(model_func)

X=torch.randn(10,4)
Y=torch.randint(0,3,(10,))
criterion=nn.CrossEntropyLoss()
optimizer=optim.Adam(model_func.parameters(),lr=0.01)
print(X)

epoch=120
for e in range(epoch):
    optimizer.zero_grad()
    outputs=model_func(X)
    loss=criterion(outputs,Y)
    loss.backward()
    optimizer.step()

    if(e+1)%10==0:
        print(f"EPOCH[{e+1}]/50, Loss:{loss.item():4f}")
