import torch

device = torch.device("cuda")

a = torch.randn(5000, 5000).to(device)
b = torch.randn(5000, 5000).to(device)

c = torch.matmul(a,b)

torch.cuda.synchronize()

print("matrix multiplications completed")

print("Tensor device: ", c.device)

print("GPU name: ", torch.cuda.get_device_name(0))

print("GPU Memory Allocated: ", round(torch.cuda.memory_allocated() / 1024**3), "GB")

print("GPU computation successfully")