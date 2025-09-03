import cv2
import numpy as np

storage = []
for i in range(1,42):
    img = cv2.imread(f'Cropped_Fig/frame_image_Cropped_{i}.png')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
    white_pixels = np.sum(binary == 255)
    print(white_pixels)
    check_pixels = white_pixels 
    total_pixels = binary.size
    uncoverd = check_pixels/total_pixels
    storage.append(uncoverd*100)

print(storage)