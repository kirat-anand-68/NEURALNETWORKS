import torch
import matplotlib.pyplot as plt
# uniform_noise=torch.rand((256,256,3))
# plt.imshow(uniform_noise.numpy())
# plt.title("Uniform Noise Image(RGB)")
# plt.axis("off")
# plt.show()

## TENSOR OF ZERO'S AND ONE's
# zero_tensor=torch.zeros(256,256)
# print(zero_tensor)
# plt.imshow(zero_tensor.numpy(),cmap='grey',vmin=0,vmax=1)
# plt.title("DARK IMAGE")
# plt.axis('off')
# plt.show()

# CREATING THE TENSOR OF ONES
ones_tensor=torch.ones(256,256)
print(ones_tensor)
plt.imshow(ones_tensor.numpy(),cmap='grey',vmin=0,vmax=1)
plt.title("WHITE IMAGE")
plt.axis('off')
plt.show()