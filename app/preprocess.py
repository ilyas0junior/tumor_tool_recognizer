import pydicom
import numpy as np
import torch
from skimage.transform import resize

def load_dicom(path):
    """Load DICOM file and normalize pixel values"""
    dicom = pydicom.dcmread(path)
    img = dicom.pixel_array.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min())  # Normalize to [0, 1]
    return img

def preprocess_image(img, target_size=(256, 256)):
    """Resize and add channel dimension for PyTorch"""
    img = resize(img, target_size)  
    img = np.expand_dims(img, axis=0)  # Add channel dim (1, 256, 256)
    return torch.from_numpy(img).unsqueeze(0)  # Add batch dim (1, 1, 256, 256)