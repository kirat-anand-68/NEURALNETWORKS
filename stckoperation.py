import torch
tensor1=torch.tensor([1,2,3])
tensor2=torch.tensor([4,5,6])


print(tensor1.ndim)
print(tensor2.size())

stacked_tensor_dim_0=torch.stack((tensor1,tensor2),dim=0)
print(stacked_tensor_dim_0)

stacked_tensor_dim_0=torch.stack((tensor1,tensor2),dim=1)
print(stacked_tensor_dim_0)
tensor3=torch.tensor([7,8,9])
stacked_new=torch.stack((tensor1,tensor2,tensor3),dim=0)
print(stacked_new)

#STACKING THE 2D TENSOR
tensor_new=torch.tensor([[1,2],[3,4]])
tensor_new_2=torch.tensor([[5,6],[7,8]])
stacked_torch_new=torch.stack((tensor_new,tensor_new_2),dim=1)
print(stacked_torch_new)