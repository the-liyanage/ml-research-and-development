import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt 


# convert images into PyTorch tensors
transform = transforms.ToTensor()

# download and load MNIST
mnist_train = datasets.MNIST(
    root ="./data",
    train = True,
    download = True,
    transform = transform
    
)

# download and load fashion-MNIST
fashion_train = datasets.FashionMNIST(
    root = "./data",
    train = True, 
    download = True,
    transform = transform
)

# inspect dataset sizes 
print("MNIST size:", len(mnist_train))
print("Fashion-MNIST size:", len(fashion_train))

# extract one image and its label
image, label = mnist_train[0]

print("\nMNIST sample:")
print("Image shape:", image.shape)
print("Data type:", image.dtype)
print("Minimum pixel:", image.min().item())
print("Maximum pixel:", image.max().item())
print("Label:", label)


# display 
plt.imshow(image.squeeze(), cmap = "gray")
plt.title(f"MNIST digit: {label}")
plt.axis("off")
plt.show()