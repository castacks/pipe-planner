import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Target maps
TARGET_MAPS = ['50010535_PLAN1', '50010535_PLAN2', '50015848', '50015847']


def get_grid_start_points(map_dir, n_rows=3, n_cols=4, margin_ratio=0.05):
    """
    Get fixed grid start points (n_rows x n_cols) on the map.
    Points are evenly distributed across valid free space.
    
    Args:
        map_dir: Path to the map directory
        n_rows: Number of rows in the grid (default: 3)
        n_cols: Number of columns in the grid (default: 4)
        margin_ratio: Margin from edges as ratio of map size (default: 0.05)
    
    Returns:
        List of [row, col] start points
    """
    occ_map_path = os.path.join(map_dir, 'occ_map.npy')
    valid_space_path = os.path.join(map_dir, 'valid_space.npy')
    
    if not os.path.exists(occ_map_path):
        return None

    # Load maps
    occ_map = np.load(occ_map_path)
    map_height, map_width = occ_map.shape
    
    # Load valid space - valid_space > 0 means valid (room labels)
    if os.path.exists(valid_space_path):
        valid_space = np.load(valid_space_path)
        # Valid space is where occ_map is 0 (free) AND valid_space > 0 (in a room)
        free_mask = (occ_map == 0) & (valid_space > 0)
    else:
        free_mask = (occ_map == 0)

    # Define margins
    margin_h = int(map_height * margin_ratio)
    margin_w = int(map_width * margin_ratio)
    
    # Calculate grid positions
    row_positions = np.linspace(margin_h, map_height - margin_h, n_rows).astype(int)
    col_positions = np.linspace(margin_w, map_width - margin_w, n_cols).astype(int)
    
    # Calculate the expected spacing between points
    row_spacing = (map_height - 2 * margin_h) / (n_rows - 1) if n_rows > 1 else map_height
    col_spacing = (map_width - 2 * margin_w) / (n_cols - 1) if n_cols > 1 else map_width
    # Allow search radius up to 70% of spacing to find valid points while maintaining some uniformity
    max_search_radius = int(min(row_spacing, col_spacing) * 0.7)
    
    start_points = []
    
    for r in row_positions:
        for c in col_positions:
            # Find nearest valid point with limited search radius
            point = find_nearest_valid_point(r, c, free_mask, search_radius=max_search_radius)
            if point is not None:
                start_points.append(point)
            else:
                print(f"  Warning: Could not find valid point near ({r}, {c}) within radius {max_search_radius}")
    
    return start_points


def find_nearest_valid_point(target_row, target_col, free_mask, search_radius=100):
    """
    Find the nearest valid (free) point to the target location.
    
    Args:
        target_row: Target row position
        target_col: Target column position
        free_mask: Boolean mask of free space
        search_radius: Maximum search radius (default: 100)
    
    Returns:
        [row, col] of nearest valid point, or None if not found
    """
    map_height, map_width = free_mask.shape
    
    # Check if target itself is valid
    if 0 <= target_row < map_height and 0 <= target_col < map_width:
        if free_mask[target_row, target_col]:
            return [int(target_row), int(target_col)]
    
    # Search in expanding squares
    for radius in range(1, search_radius + 1):
        best_point = None
        best_dist = float('inf')
        
        # Check all points at this radius
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if abs(dr) != radius and abs(dc) != radius:
                    continue  # Only check border of the square
                
                r = target_row + dr
                c = target_col + dc
                
                if 0 <= r < map_height and 0 <= c < map_width:
                    if free_mask[r, c]:
                        dist = dr**2 + dc**2
                        if dist < best_dist:
                            best_dist = dist
                            best_point = [int(r), int(c)]
        
        if best_point is not None:
            return best_point
    
    return None


def visualize_start_points(map_dir, map_name, start_points, save_dir=None):
    """
    Visualize start points on the map with red stars.
    
    Args:
        map_dir: Path to the map directory
        map_name: Name of the map
        start_points: List of [row, col] start points
        save_dir: Directory to save the figure (optional)
    """
    occ_map_path = os.path.join(map_dir, 'occ_map.npy')
    room_map_path = os.path.join(map_dir, 'room_map.npy')
    
    occ_map = np.load(occ_map_path)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Try to load room map for colorful visualization
    if os.path.exists(room_map_path):
        room_map = np.load(room_map_path)
        
        # Create colormap for rooms
        num_rooms = int(room_map.max()) + 1
        np.random.seed(42)  # For consistent colors
        colors = plt.cm.Pastel1(np.linspace(0, 1, num_rooms))
        colors = np.vstack([[1, 1, 1, 1], colors])  # Add white for background
        
        # Shift room indices by 1 to reserve 0 for walls
        display_map = room_map.copy() + 1
        display_map[occ_map == 1] = 0  # Walls become black
        
        cmap = ListedColormap(colors)
        ax.imshow(display_map, cmap=cmap, interpolation='nearest')
    else:
        # Simple binary visualization
        ax.imshow(occ_map, cmap='gray_r', interpolation='nearest')
    
    # Plot start points as red stars
    if start_points:
        rows = [p[0] for p in start_points]
        cols = [p[1] for p in start_points]
        ax.scatter(cols, rows, marker='*', c='red', s=200, edgecolors='darkred', linewidths=0.5, zorder=10)
    
    ax.set_title(f'{map_name}', fontsize=14)
    ax.set_xlabel('Column (x)')
    ax.set_ylabel('Row (y)')
    
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'{map_name}_start_points.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.close()


def show_point_on_map(map_dir, row, col, map_name=None):
    """
    Display a single coordinate as a red point on the map using matplotlib.
    
    Args:
        map_dir: Path to the map directory
        row: Row coordinate (y)
        col: Column coordinate (x)
        map_name: Name of the map for title (optional)
    """
    occ_map_path = os.path.join(map_dir, 'occ_map.npy')
    room_map_path = os.path.join(map_dir, 'room_map.npy')
    
    if not os.path.exists(occ_map_path):
        print(f"Map not found: {occ_map_path}")
        return
    
    occ_map = np.load(occ_map_path)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Try to load room map for colorful visualization
    if os.path.exists(room_map_path):
        room_map = np.load(room_map_path)
        
        # Create colormap for rooms
        num_rooms = int(room_map.max()) + 1
        np.random.seed(42)  # For consistent colors
        colors = plt.cm.Pastel1(np.linspace(0, 1, num_rooms))
        colors = np.vstack([[1, 1, 1, 1], colors])  # Add white for background
        
        # Shift room indices by 1 to reserve 0 for walls
        display_map = room_map.copy() + 1
        display_map[occ_map == 1] = 0  # Walls become black
        
        cmap = ListedColormap(colors)
        ax.imshow(display_map, cmap=cmap, interpolation='nearest')
    else:
        # Simple binary visualization
        ax.imshow(occ_map, cmap='gray_r', interpolation='nearest')
    
    # Plot the single point as a red dot
    ax.scatter(col, row, marker='o', c='red', s=50, edgecolors='darkred', linewidths=1, zorder=10, label=f'({col}, {row})')
    
    # Add coordinate annotation
    ax.annotate(f'({col}, {row})', (col, row), 
                textcoords="offset points", xytext=(7, 7),
                fontsize=8, color='red', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    title = f'{map_name}' if map_name else 'Map'
    ax.set_title(f'{title} - Point at (col={col}, row={row})', fontsize=14)
    ax.set_xlabel('Column (x)')
    ax.set_ylabel('Row (y)')
    
    plt.tight_layout()
    plt.show()  # Display immediately


def show_points_on_map(map_dir, points, map_name=None, downscale=2):
    """
    Display multiple coordinates as red points on the map using matplotlib.
    
    Args:
        map_dir: Path to the map directory
        points: List of [col, row] coordinates at 10px/m scale (exploration scale)
        map_name: Name of the map for title (optional)
        downscale: Downscale factor for raw map (default: 2, raw maps are 20px/m)
    """
    from skimage.measure import block_reduce
    
    occ_map_path = os.path.join(map_dir, 'occ_map.npy')
    room_map_path = os.path.join(map_dir, 'room_map.npy')
    
    if not os.path.exists(occ_map_path):
        print(f"Map not found: {occ_map_path}")
        return
    
    occ_map = np.load(occ_map_path)
    
    # Downscale map to match exploration resolution (10px/m)
    if downscale > 1:
        occ_map = block_reduce(occ_map, block_size=(downscale, downscale), func=np.min)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Try to load room map for colorful visualization
    if os.path.exists(room_map_path):
        room_map = np.load(room_map_path)
        if downscale > 1:
            room_map = block_reduce(room_map, block_size=(downscale, downscale), func=np.min)
        
        # Create colormap for rooms
        num_rooms = int(room_map.max()) + 1
        np.random.seed(42)  # For consistent colors
        colors = plt.cm.Pastel1(np.linspace(0, 1, num_rooms))
        colors = np.vstack([[1, 1, 1, 1], colors])  # Add white for background
        
        # Shift room indices by 1 to reserve 0 for walls
        display_map = room_map.copy() + 1
        display_map[occ_map == 1] = 0  # Walls become black
        
        cmap = ListedColormap(colors)
        ax.imshow(display_map, cmap=cmap, interpolation='nearest')
    else:
        # Simple binary visualization
        ax.imshow(occ_map, cmap='gray_r', interpolation='nearest')
    
    # Plot all points as red dots
    for col, row in points:
        ax.scatter(col, row, marker='o', c='red', s=50, edgecolors='darkred', linewidths=1, zorder=10)
        # Add coordinate annotation
        ax.annotate(f'{col},{row}', (col, row), 
                    textcoords="offset points", xytext=(5, 5),
                    fontsize=7, color='red', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    
    title = f'{map_name}' if map_name else 'Map'
    ax.set_title(f'{title} - {len(points)} points @ 10px/m', fontsize=14)
    ax.set_xlabel('Column (x)')
    ax.set_ylabel('Row (y)')
    
    plt.tight_layout()
    plt.show()  # Display immediately


def get_valid_start_points(map_dir, num_points=2):
    """Original random sampling function (kept for reference)"""
    occ_map_path = os.path.join(map_dir, 'occ_map.npy')
    valid_space_path = os.path.join(map_dir, 'valid_space.npy')
    
    if not os.path.exists(occ_map_path):
        return None

    occ_map = np.load(occ_map_path)
    
    if os.path.exists(valid_space_path):
        valid_space = np.load(valid_space_path)
        free_indices = np.argwhere((occ_map == 0) & (valid_space == 1))
    else:
        free_indices = np.argwhere(occ_map == 0)

    if len(free_indices) == 0:
        return []

    random_indices = np.random.choice(len(free_indices), size=min(num_points, len(free_indices)), replace=False)
    start_points = free_indices[random_indices]
    
    return start_points.tolist()


def main():
    # Adjust path to your kth_test_maps directory
    base_dir = os.path.join(os.path.dirname(__file__), '../kth_test_maps')
    save_dir = os.path.join(os.path.dirname(__file__), '../kth_test_maps/start_point_visualizations')
    
    if not os.path.exists(base_dir):
        print(f"Directory not found: {base_dir}")
        return

    print("=" * 60)
    print("Sampling 3x4 grid start points for target maps")
    print("=" * 60)
    
    all_map_starts = {}
    
    for map_name in TARGET_MAPS:
        map_path = os.path.join(base_dir, map_name)
        
        if not os.path.exists(map_path):
            print(f"\n[{map_name}] Map directory not found")
            continue
        
        print(f"\n[{map_name}]")
        points = get_grid_start_points(map_path, n_rows=3, n_cols=4)
        
        if points:
            all_map_starts[map_name] = points
            print(f"  Found {len(points)} start points:")
            for i, (r, c) in enumerate(points):
                print(f"    Point {i+1:2d}: (row={r:4d}, col={c:4d})")
            
            # Visualize and save
            visualize_start_points(map_path, map_name, points, save_dir)
        else:
            print(f"  No valid points found")
    
    # Print as Python dict for easy copy-paste
    print("\n" + "=" * 60)
    print("Copy-paste ready format:")
    print("=" * 60)
    print("\nMAP_STARTS = {")
    for map_name, points in all_map_starts.items():
        print(f"    '{map_name}': {points},")
    print("}")


if __name__ == "__main__":
    # Example: Show multiple points on a map
    base_dir = os.path.join(os.path.dirname(__file__), '../kth_test_maps')
    map_dir = os.path.join(base_dir, '50010536_PLAN3')
    
    # 12 points: [col, row] format at 10px/m scale
    points = [
        [15, 25],     [415, 25],    [690, 25],    [975, 25],
        [9, 150],    [415, 150],   [690, 150],   [890, 150],
        [15, 275],    [415, 275],   [690, 275],   [975, 275],
    ]
    show_points_on_map(map_dir, points, map_name='50010536_PLAN3')
    
    # main()  # 주석처리: 그리드 시작점 샘플링 기능








