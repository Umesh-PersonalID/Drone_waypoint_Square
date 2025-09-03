import matplotlib.pyplot as plt
import matplotlib.animation as animation
import networkx as nx
import numpy as np
import sys, os
from mlrose_hiive import TSPOpt, genetic_alg, simulated_annealing
import matplotlib.patches as patches

# Add current dir to path for importing grid_generator
sys.path.append(os.path.dirname(__file__))
from Square_Grid_Generator import generate_square_grid, get_neighbors
from networkx.algorithms.euler import is_eulerian, is_semieulerian, eulerian_circuit
from networkx.algorithms.approximation import traveling_salesman_problem
from networkx.algorithms.approximation import christofides, asadpour_atsp, greedy_tsp, simulated_annealing_tsp, threshold_accepting_tsp
from matplotlib.lines import Line2D
from shapely.geometry import LineString, Point
import time




output_folder = "Overlap_Fig"
os.makedirs(output_folder, exist_ok=True)

my_range = np.linspace(1,1.41,42)
print(my_range)

radius = my_range

rows = 11
cols = 14

edge_visits = {}

count = 0
G = nx.MultiGraph()


def save_final_frame(radius_value, count):
    final_filename = os.path.join(output_folder, f"frame_radius_{count}.png")
    fig.savefig(final_filename, dpi=100)
    print(f"✅ Saved: {final_filename}")
    

def get_node_coordinates(G):
    return [G.nodes[n]["pos"] for n in G.nodes]



def plot_grid_with_edges(centers, neighbors, side_length):
    
    for (x, y) in centers:
        square = patches.Rectangle(
            (x - side_length / 2, y - side_length / 2), 
            width=side_length, height=side_length,
            edgecolor='black', facecolor='white', alpha=0.5
        )
        ax.add_patch(square)

    ax.set_aspect('equal')
    ax.set_xlim(min(x for x, _ in centers) - side_length, max(x for x, _ in centers) + side_length)
    ax.set_ylim(min(y for _, y in centers) - side_length, max(y for _, y in centers) + side_length)
    plt.title("Square Grid with Neighbors (Spacing = √2)")
    
    
def interpolate_path(path, pos, steps_per_edge=20):
    smooth_x, smooth_y = [], []
    for i in range(len(path) - 1):
        x1, y1 = pos[path[i]]
        x2, y2 = pos[path[i+1]]
        xs = np.linspace(x1, x2, steps_per_edge)
        ys = np.linspace(y1, y2, steps_per_edge)
        smooth_x.extend(xs)
        smooth_y.extend(ys)
    return smooth_x, smooth_y


# Animate and save for each radius
for count, r in enumerate(radius):
    print(f"Processing radius {r:.4f} ({count+1}/{len(radius)})")

    # === RECREATE FIGURE PER RADIUS TO AVOID OVERLAPS ===
    fig, ax = plt.subplots(figsize=(10, 8), dpi=100)

    centers = generate_square_grid(r, rows, cols)
    neighbors = get_neighbors(centers, r)
    G.clear()
    for i, (x, y) in enumerate(centers):
        G.add_node(i, pos=(x, y))

    for (p1, p2) in neighbors:
        u = centers.index(p1)
        v = centers.index(p2)
        dist = np.linalg.norm(np.array(p1) - np.array(p2))
        G.add_edge(u, v, weight=dist)
        
    plot_grid_with_edges(centers, neighbors, np.sqrt(2))
    
    x_min = min(x for x, _ in centers) - r
    x_max = max(x for x, _ in centers) + r
    y_min = min(y for _, y in centers) - r
    y_max = max(y for _, y in centers) + r

    print("x_min, x_max, y_min, y_max", x_min, x_max, y_min, y_max)
    
    ax.plot([x_min , x_max], [y_min , y_min], color='pink', linewidth=4)  # bottom
    ax.plot([x_max, x_max], [y_min, y_max], color='pink', linewidth=4)  # right
    ax.plot([x_max, x_min], [y_max, y_max], color='pink', linewidth=4)  # top
    ax.plot([x_min, x_min], [y_max, y_min], color='pink', linewidth=4)  # left
    path = [
        1, 2, 3, 4, 18, 19, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 28, 42, 41, 27, 26, 25, 24, 38, 37,
        23, 22, 36, 50, 64, 63, 49, 35, 21, 20, 34, 33, 47, 48, 62, 76, 77, 78, 92, 91, 90, 104, 118,
        117, 103, 89, 75, 61, 60, 59, 58, 72, 73, 74, 88, 102, 116, 130, 131, 132, 133, 119, 105, 106,
        120, 134, 135, 136, 122, 121, 107, 93, 79, 80, 66, 65, 51, 52, 53, 39, 40, 54, 68, 67, 81, 95,
        94, 108, 109, 123, 137, 138, 124, 110, 111, 97, 96, 82, 83, 69, 55, 56, 70, 84, 98, 112, 126,
        125, 139, 140, 154, 153, 152, 151, 150, 149, 148, 147, 146, 145, 144, 143, 129, 115, 101, 87,
        86, 100, 114, 128, 142, 141, 127, 113, 99, 85, 71, 57, 43, 44, 45, 46, 32, 31, 17, 16, 30, 29, 15
    ]
    path = [x-1 for x in path]
    pos = nx.get_node_attributes(G, 'pos')
    smooth_x, smooth_y = interpolate_path(path, pos, steps_per_edge=10)

    drone_dot = plt.Circle((0, 0), radius=r*0.5, color='blue', zorder=20,alpha=0.02)
    ax.add_patch(drone_dot)

    drone_path_line, = ax.plot([], [], 'bo' , markersize=(35*r), alpha=0.02, zorder=5)
    path_x, path_y = [], []

    def init():
        drone_dot.center = (0, 0)
        drone_path_line.set_data([0], [0])
        return drone_dot, drone_path_line

    def update(frame):
        x, y = smooth_x[frame], smooth_y[frame]
        path_x.append(x)
        path_y.append(y)
        drone_dot.center = (x, y)
        drone_path_line.set_data(path_x, path_y)
        return drone_dot, drone_path_line

    ani = animation.FuncAnimation(
        fig, update, frames=len(smooth_x), init_func=init,
        blit=True, interval=1, repeat=False
    )


    for i in range(len(smooth_x)):
        update(i)
    save_final_frame(r, count)

    plt.close(fig)  