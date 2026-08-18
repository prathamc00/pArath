import os
import cv2
import numpy as np

base_dir = r"c:\Users\prath\Desktop\pArath\data_local_debug"
real_dir = os.path.join(base_dir, "real")
fake_dir = os.path.join(base_dir, "fake")

os.makedirs(real_dir, exist_ok=True)
os.makedirs(fake_dir, exist_ok=True)

# Create 4 dummy real images
for i in range(4):
    img = np.random.randint(0, 256, (380, 380, 3), dtype=np.uint8)
    cv2.imwrite(os.path.join(real_dir, f"real_{i}.jpg"), img)

# Create 4 dummy fake images
for i in range(4):
    img = np.random.randint(0, 256, (380, 380, 3), dtype=np.uint8)
    cv2.imwrite(os.path.join(fake_dir, f"fake_{i}.jpg"), img)

print("Dummy dataset created at:", base_dir)
