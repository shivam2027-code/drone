import cv2
import numpy as np

def compute_exg(image):
    image = image.astype("float32")
    
    B = image[:,:,0]
    G = image[:,:,1]
    R = image[:,:,2]
    
    exg = (2 * G) - R - B
    exg = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX)
    
    return exg.astype("uint8")
