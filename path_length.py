import numpy as np
import pandas as pd

# Load coordinates
df = pd.read_csv("Square_grid.csv")
coordinates = df[['x', 'y']].to_numpy()
print(coordinates)
# Your path
path = [
    1, 2, 3, 4, 18, 19, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 28, 42, 41, 27, 26, 25, 24, 38, 37,
    23, 22, 36, 50, 64, 63, 49, 35, 21, 20, 34, 33, 47, 48, 62, 76, 77, 78, 92, 91, 90, 104, 118,
    117, 103, 89, 75, 61, 60, 59, 58, 72, 73, 74, 88, 102, 116, 130, 131, 132, 133, 119, 105, 106,
    120, 134, 135, 136, 122, 121, 107, 93, 79, 80, 66, 65, 51, 52, 53, 39, 40, 54, 68, 67, 81, 95,
    94, 108, 109, 123, 137, 138, 124, 110, 111, 97, 96, 82, 83, 69, 55, 56, 70, 84, 98, 112, 126,
    125, 139, 140, 154, 153, 152, 151, 150, 149, 148, 147, 146, 145, 144, 143, 129, 115, 101, 87,
    86, 100, 114, 128, 142, 141, 127, 113, 99, 85, 71, 57, 43, 44, 45, 46, 32, 31, 17, 16, 30, 29, 15
]
path = [x - 1 for x in path]

# Compute total path length
total_distance = 0.0
for i in range(len(path) - 1):
    p1 = coordinates[path[i]]
    p2 = coordinates[path[i+1]]
    total_distance += np.linalg.norm(p2 - p1)

print(f"Total Path Length = {total_distance:.4f}")
