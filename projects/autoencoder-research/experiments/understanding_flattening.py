import torch
from torchvision import datasets,  transforms

transform = transforms.ToTensor()

dataset = datasets.MNIST(
    root = "./projects/autoencoder-research/data",
    train = True, 
    download = True, 
    transform = transform
)

image, label = dataset[0]

print("Original shape:", image.shape)

# flatten the image
flattened = image.view(-1)


print("Flattened shape:", flattened.shape)

print("Original number of values:", image.numel())
print("Flattened number of values:", flattened.numel())


# reconstruct the original dimensions
reshaped = flattened.view(1, 28, 28)

print("Reshaped shape:", reshaped.shape)

# values remain identical (check)
print("Are pixel values identical:", torch.equal(image, reshaped))