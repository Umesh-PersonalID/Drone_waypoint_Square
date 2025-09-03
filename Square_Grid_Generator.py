import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import math

def generate_square_grid(radius, rows, cols):
    centers = []
    spacing = math.sqrt(2) # √2 spacing in both directions

    for row in range(rows):
        for col in range(cols):
            x = col * spacing
            y = row * spacing
            centers.append((x, y))
    return centers

def plot_squares(centers, side_length):
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for (x, y) in centers:
        # Adjust position so the square is centered at (x, y)
        square = patches.Rectangle(
            (x - side_length / 2, y - side_length / 2), 
            width=side_length, height=side_length,
            edgecolor='black', facecolor='blue', alpha=0.5
        )
        ax.add_patch(square)

    ax.set_aspect('equal')
    ax.set_xlim(min(x for x, _ in centers) - side_length, max(x for x, _ in centers) + side_length)
    ax.set_ylim(min(y for _, y in centers) - side_length, max(y for _, y in centers) + side_length)
    plt.title("Square Grid (Spacing = √2)")
    plt.show()


def get_neighbors(centers, radius):
    neighbors = []
    for i, (x1, y1) in enumerate(centers):
        for j, (x2, y2) in enumerate(centers):
            if i < j:
                dist = np.hypot(x2 - x1, y2 - y1)
                if np.isclose(dist, math.sqrt(2), atol=0.05) or np.isclose(dist, 2 * radius, atol=0.05):
                    neighbors.append(((x1, y1), (x2, y2)))
    return neighbors


def plot_squares(centers, side_length, neighbors=None):
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot neighbors if provided
    if neighbors:
        for (p1, p2) in neighbors:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color='red', linewidth=1)

    for (x, y) in centers:
        square = patches.Rectangle(
            (x - side_length / 2, y - side_length / 2), 
            width=side_length, height=side_length,
            edgecolor='black', facecolor='blue', alpha=0.5
        )
        ax.add_patch(square)

    ax.set_aspect('equal')
    ax.set_xlim(min(x for x, _ in centers) - side_length, max(x for x, _ in centers) + side_length)
    ax.set_ylim(min(y for _, y in centers) - side_length, max(y for _, y in centers) + side_length)
    plt.title("Square Grid with Neighbors (Spacing = √2)")
    plt.show()
    
    
def main():
    radius = 1           # Used to compute spacing
    side_length = math.sqrt(2)
    rows = 11
    cols = 14

    centers = generate_square_grid(radius, rows, cols)
    print("Total squares:", len(centers))
    neighbors = get_neighbors(centers, radius)
    plot_squares(centers, side_length, neighbors)

if __name__ == "__main__":
    main()
