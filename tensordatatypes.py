## DATATYPES
# floating most deepr learning work
# integers categorical data
# boolean values used to create the mak ank the logical operations
# complex number advanced computation
from importlib.metadata import requires

# for memory computation float 32 << float 64
# float 64 is more precise than the float 32
import torch
#from torch.onnx.symbolic_opset9 import tensor

# default_tensor=torch.tensor([1.5,2.5,3.5],dtype=torch.float64)
# print(default_tensor.dtype)
#
# int_tensor=torch.tensor([1,2,3])
# print(int_tensor.dtype)
#
# bool_tensor=torch.tensor([True,False,True],dtype=torch.bool)
# print(bool_tensor)
#
#
# float_tensor=torch.tensor([1.5,2.5,3.5])
# print(float_tensor.dtype)
# print(float_tensor)
# int2_tensor=float_tensor.to(torch.int64)
# print(int2_tensor)

#IMPACT OF DATATYPE

# float32_tensor=torch.ones(1000,dtype=torch.float32)
# float64_tensor=torch.ones(1000,dtype=torch.float64)
# #element_size provide the size of the one element in bytes
# #nelements give the total number of the element in tensor
# print("Memory used by the 32 tensor is :",float32_tensor.element_size()*float32_tensor.nelement())
# print("Memory used by the 64 tensor is :",float64_tensor.element_size()*float32_tensor.nelement())
# float 64 high precision computation
# int 64 tensor indices
# float 16 half precision of your default floating dtpye, reduce memory usage
# complex64 32 bit complex number used fo rth eavanced computation

## TENSOR MANIPULATION
# reshaping teh tensor
# slicing in the tensor
# joining the tensor , splitting the tensor, transposing the tensor
# permuting the tensor
## RESHAPING THE TENSOR
# original_tensor=torch.arange(12)
# print(original_tensor)
#
# reshape_tensor=original_tensor.reshape(2,6)
# print(reshape_tensor)
# print(reshape_tensor.nelement())

# view
#view wil be work if the original tensor is the contigous in the memory
# flattened_tensor=original_tensor.view(-1)
# print(flattened_tensor)
#
# #SLCING EXTRACT THE SPECIFIC PORTION OF THE TENSOR
# tensor_a=torch.tensor([[1,2,3],[4,5,6],[7,8,9]])
# print(tensor_a)
# print(tensor_a.ndim)
## JOIN TENSOR
# torch.cat()--> mrges tensor along an exisiting tensor dimension

# tensor1=torch.tensor([[1,2],[3,4]])
# tensor2=torch.tensor([[1,2],[3,4]])
# print(tensor1)
# print(tensor2)
# print('='*23)
# concat_tensor_rows=torch.cat((tensor1,tensor2),dim=0)
# concat_tensor_col=torch.cat((tensor1,tensor2),dim=1)
# print(concat_tensor_col)
# print(concat_tensor_rows)
#
# #STACK-> it creates a new diension which increases thetensor rank
# print(tensor1.shape)
# print(tensor2.shape)
# concat_tensor_rows=torch.stack((tensor1,tensor2),dim=0)
# concat_tensor_col=torch.stack((tensor1,tensor2),dim=1)
#
# print(concat_tensor_col.shape)
# print(concat_tensor_rows.shape)
#
# print(concat_tensor_col)
# print(concat_tensor_rows)

#SPLITING
#torch.chunk()- divides the tensor into the equal size chunks
#torch.split()- allows uneven split based on the size

#torch.chunk()
# tensor=torch.arange(12)
# chunk=torch.chunk(tensor,3,dim=0)
# print(chunk)
# #torch,split
#
# splits=torch.split(original_tensor,5,dim=0)
#
# print(splits)
# for split in splits:
#     print(split)


# ********************************TRANSPOSING AND PERMUTING***********************
#transpose()-> swaps two dimensions. m*n->n*m
#permute()-> Rearranges all dimensions in the specific .

# tensor=torch.arange(24).reshape(12,2)
# tensor2=tensor.transpose(0,1)
# print(tensor.shape)
# print(tensor2.shape)
#
# l=[0,1,2,3,4]
#
# tensor_original=torch.arange(24).reshape(2,3,4)
# print(2*3*4)
#
# print(tensor_original.shape)
# print(tensor_original)
#
# permuted_tensor=tensor_original.permute(2,0,1)
# print(permuted_tensor)
# print(permuted_tensor.shape)

## CLONING AND DETACHING
import copy
a=[1,2,3]
b=copy.deepcopy(a)
print(a)
print(b)

tensor=torch.ones(3,3,requires_grad=True)# part of the computation graph 
clones_tensor=tensor.clone()
tensor.detach()# detach the tensor from the computational task.
