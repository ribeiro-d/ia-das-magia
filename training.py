import numpy as np
from tensorflow import keras
from pathlib import Path
from PIL import Image
from model import SIMBOLS, create_model

def read_data(data_dir="data"):
    images = []
    labels = []
    
    for indice, simbolo in enumerate(SIMBOLS):
        folder = Path(data_dir) / simbolo
        
        for arquive in folder.glob("*.png"):
            img = Image.open(arquive).convert("L").resize((64, 64))
            
            array = np.array(img) / 255.0
            
            array = array.reshape(64, 64, 1)
            
            images.append(array)
            labels.append(indice)
            
    return np.array(images), np.array(labels)
