import torch

# Check if CUDA is available
if torch.cuda.is_available():
    device = torch.device("cuda")   # Use GPU
    print("CUDA is available! Using GPU...")
else:
    device = torch.device("cpu")    # Fallback to CPU
    print("CUDA not available, using CPU.")

# Create two random tensors
x = torch.rand((1000, 1000), device=device)
y = torch.rand((1000, 1000), device=device)

# Perform matrix multiplication on GPU
z = torch.matmul(x, y)

print("Result shape:", z.shape)
print("Computation done on:", device)
