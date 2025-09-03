from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Load image
Overlap_Tracker = []

for i in range(0,42):
    image_path = f"Overlap_Cropped/frame_image_Cropped_{i}.png"  # Replace with your path
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    # Set threshold for overlap detection (tuned for blue channel)
    threshold = 186
    overlap_mask = image_np.copy()
    # Extract blue channel
    Red_channel = image_np[:, :, 0]  # Assuming the blue channel is the third channel
    Visiter_mast = []
    for i in range(Red_channel.shape[0]):
        for j in range(Red_channel.shape[1]):
            if Red_channel[i, j] < threshold:
                Visiter_mast.append((i, j))
                overlap_mask[i, j] = [255, 0, 0]  # Mark these pixels in the overlap mask

    percentage_overlap = (len(Visiter_mast) / (Red_channel.shape[0] * Red_channel.shape[1])) * 100
    print(percentage_overlap)
    Overlap_Tracker.append(percentage_overlap)

print(Overlap_Tracker)