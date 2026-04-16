import torch
matrix=torch.tensor([[1.,2.,3.],
              [4.,5.,6.],
              [7.,8.,9.]])
print(matrix)
print(matrix.sum())
print(matrix.min())
print(matrix.max())
print(matrix.mean())
##dim=0 rows
##dim1 columns
# # print(matrix.sum(dim=0))
# # print(matrix.min(dim=0))
# # print(matrix.max(dim=1))
# # print(matrix.mean(dim=1))
#
# cumulative_sum=matrix.cumsum(dim=0)
# print(cumulative_sum)
#
#
# cumulative_prod=matrix.cumprod(dim=0)
# print(cumulative_prod)
#
# ##ADVANCED AGGREAGTAION
# masked_matrix_sum=matrix[matrix>8].sum()
# print(masked_matrix_sum)
#
# non_zero=matrix.nonzero().size()
# print(non_zero)
#
# ##NORMALIZED MATRIX
# max_v=matrix.max()
# min_v=matrix.min()
# normalized_matrix=(matrix-min_v)/(max_v-min_v)
#
# print(normalized_matrix)

##************VIEW AND RESHAPE BOTH ARE USED TO CHANGE THE SHAPE OF THE TENSORS
# the data remains same in the memory nut the data sticks
##when there is need of the efficient operation then we use the non contigous data

tensor=torch.arange(12)
reshaped_tensor_view=tensor.reshape(2,6)
reshaped_tensor_reshape=tensor.reshape(2,6)

print(reshaped_tensor_view)
print(reshaped_tensor_reshape)
print(reshaped_tensor_view.shape)
print(tensor.is_contiguous())

inferred_shape=tensor.view(3,-1)
print(inferred_shape)
print(inferred_shape.shape)

tensor3D=torch.arange(24).reshape(2,3,4)
print(tensor3D)
flattened=tensor3D.view(-1)
print(flattened)
print(flattened.is_contiguous())

#transpose the data help in loosing it integrity.
