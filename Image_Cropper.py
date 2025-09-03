import cv2
import numpy as np

for i in range(0,42):

    image = cv2.imread(f"Overlap_Fig/frame_radius_{i}.png")  # use full path if needed


    x, y, w, h = 155, 122, 717, 565
    cropped = image[y:y+h, x:x+w]
    cv2.imwrite(f"Overlap_Cropped/frame_image_Cropped_{i}.png", cropped)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

