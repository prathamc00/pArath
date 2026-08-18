from facenet_pytorch import MTCNN
import torch
mtcnn = MTCNN(keep_all=True, device='cuda')
print("MTCNN loaded successfully")