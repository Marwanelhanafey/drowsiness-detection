import cv2
import numpy as np

IMG_SIZE = 24

def preprocess_eye(eye_img):
    eye_img = cv2.resize(eye_img, (IMG_SIZE, IMG_SIZE))
    eye_img = eye_img / 255.0
    eye_img = eye_img.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    return eye_img
    