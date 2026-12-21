import torch

print("PyTorch version:", torch.__version__)

print("MPS available:", torch.backends.mps.is_available())

print("MPS built:", torch.backends.mps.is_built())

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_avaible():
    device = torch.device("cuda")
else:
    device = torch.device("cup")
    
    
print("Selected device:", device)


# test
x = torch.randn(3, 3, device=device)
y = torch.randn(3, 3, device=device)

result = x @ y
print("Matrix multiplication result:")
print(result)