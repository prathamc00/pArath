import torch
print("CUDA available:", torch.cuda.is_available())
print("Device:", torch.cuda.get_device_name(0))
t = torch.cuda.get_device_properties(0).total_memory
print(f"Total VRAM: {t / 1e9:.2f} GB")
print(torch.cuda.memory_summary())