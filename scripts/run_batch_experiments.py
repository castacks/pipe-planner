import os
import subprocess
import re
from datetime import datetime

# ==========================================
# PASTE YOUR NOTION DATA HERE
# Format: 'map_name': [[row, col], [row, col], ...],
# ==========================================
MAP_STARTS = {
    '50052749': [[818, 580], [743, 580], [668, 580], [593, 580], [518, 580], [818, 655], [743, 655], [668, 655], [593, 655], [518, 655], [818, 730], [743, 730], [668, 730], [593, 730], [518, 730], [818, 805], [743, 805], [668, 805], [593, 805], [518, 805], [818, 880], [743, 880], [668, 880], [593, 880], [518, 880]],
    '50052750': [[818, 579], [743, 579], [668, 579], [593, 579], [518, 579], [818, 654], [743, 654], [668, 654], [593, 654], [518, 654], [818, 729], [743, 729], [668, 729], [593, 729], [518, 729], [818, 804], [743, 804], [668, 804], [593, 804], [518, 804], [818, 879], [743, 879], [668, 879], [593, 879], [518, 879]],
    '50010535_PLAN1': [[765, 564], [705, 564], [645, 564], [585, 564], [525, 564], [765, 792], [705, 792], [645, 792], [585, 792], [510, 800], [765, 1020], [705, 1020], [645, 1020], [585, 1020], [525, 1020], [765, 1248], [705, 1248], [645, 1248], [585, 1248], [525, 1248], [765, 1476], [705, 1476], [645, 1476], [585, 1476], [525, 1476]],
    '50010535_PLAN2': [[756, 564], [696, 564], [636, 564], [576, 564], [516, 564], [756, 792], [696, 792], [636, 792], [576, 792], [516, 792], [756, 1020], [696, 1020], [636, 1020], [576, 1020], [516, 1020], [756, 1248], [696, 1248], [636, 1248], [576, 1248], [516, 1248], [756, 1476], [696, 1476], [636, 1476], [576, 1476], [516, 1476]],
    '50010536_PLAN3': [[757, 507], [697, 507], [637, 507], [577, 507], [517, 507], [757, 792], [694, 792], [637, 792], [577, 792], [517, 792], [757, 1020], [697, 1020], [650, 1020], [577, 1020], [517, 1020], [757, 1321], [697, 1321], [637, 1321], [577, 1321], [517, 1321], [757, 1490], [696, 1380], [625, 1380], [577, 1380], [517, 1490]],
    '50015847': [[927, 544], [834, 544], [720, 544], [622, 544], [543, 544], [927, 913], [834, 913], [720, 913], [622, 913], [543, 913], [927, 1189], [834, 1189], [720, 1189], [622, 1189], [543, 1189], [927, 1458], [834, 1458], [777, 1458], [673, 1458], [590, 1458], [927, 1724], [841, 1724], [765, 1715], [673, 1724], [572, 1724]],
    '50015848': [[900, 547], [820, 547], [718, 547], [635, 547], [565, 547], [900, 910], [820, 860], [718, 860], [635, 860], [565, 860], [900, 1174], [820, 1174], [718, 1174], [635, 1174], [565, 1174], [900, 1510], [820, 1510], [718, 1510], [635, 1510], [565, 1510], [900, 1750], [820, 1801], [718, 1801], [635, 1801], [565, 1801]],
}

NUM_STARTS_PER_MAP = 10  # Subsample for efficiency

MODES = ['pipe', 'mapex', 'nbv-2d', 'nbh']  # NBH = plans on predicted map
EXPERIMENT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments')

# Adjust this to match the folder you want to check for existing runs
# You mentioned: experiments/20251118_test
# Note: explore.py generates new date-based folders (e.g. 20251119_test) if not overridden.
# To reliably check past runs, we might need to scan ALL YYYYMMDD_test folders or a specific one.
# Here I scan all subdirectories in experiments/
def get_existing_runs(exp_root_dir):
    """
    Scans experiment directory for runs from TODAY (20251128) or later.
    We only trust recent runs to have the new 'goal_vector' field.
    """
    existing = set()
    if not os.path.exists(exp_root_dir):
        return existing

    # Walk through all 'YYYYMMDD_test' folders
    for date_dir in os.listdir(exp_root_dir):
        # Filter: Only accept 20251128 or later
        if not date_dir.startswith("20251128"):
            # You can add logic here to accept future dates too if needed
            # But definitely skip 20251127 and older.
            if date_dir < "20251128":
                continue
        
        full_date_dir = os.path.join(exp_root_dir, date_dir)
        if not os.path.isdir(full_date_dir):
            continue
            
        # Inside date_dir, look for run folders
        for run_folder in os.listdir(full_date_dir):
            parts = run_folder.split('_')
            if len(parts) < 6:
                continue
                
            # Format: Date_Time_MapName_X_Y_Mode
            map_name = parts[2]
            start_x = parts[3]
            start_y = parts[4]
            mode = parts[5]
            
            try:
                existing.add((map_name, int(start_x), int(start_y), mode))
            except ValueError:
                continue
                
    return existing

def main():
    # 1. Find what's already done
    existing_runs = get_existing_runs(EXPERIMENT_ROOT)
    print(f"Found {len(existing_runs)} existing runs.")

    tasks_to_run = []

    # 2. Build list of tasks
    for map_name, start_points in MAP_STARTS.items():
        # Subsample start points to reduce redundancy
        # If we want 10 points and have 25, we take every 2nd or 3rd point
        step = max(1, len(start_points) // NUM_STARTS_PER_MAP)
        selected_starts = start_points[::step][:NUM_STARTS_PER_MAP]
        
        print(f"Map {map_name}: Selected {len(selected_starts)} / {len(start_points)} start points.")

        for start_pose in selected_starts:
            r, c = start_pose
            for mode in MODES:
                if (map_name, r, c, mode) in existing_runs:
                    print(f"Skipping existing: Map {map_name} at {r},{c} with {mode}")
                    continue
                
                tasks_to_run.append({
                    'map_name': map_name,
                    'start_pose': [r, c],
                    'mode': mode
                })

    print(f"\nTotal new tasks to run: {len(tasks_to_run)}")
    if not tasks_to_run:
        print("All tasks completed!")
        return

    # 3. Run tasks
    # Using the python executable from the current environment
    python_exec = "python" 
    # IMPORTANT: Use explore_flow.py as it has the updated data collection logic (goal_vector)
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "explore_flow.py")

    for i, task in enumerate(tasks_to_run):
        print(f"\n[{i+1}/{len(tasks_to_run)}] Running: Map {task['map_name']} at {task['start_pose']} with {task['mode']}")
        
        cmd = [
            python_exec, script_path,
            "--collect_world_list", task['map_name'],
            "--start_pose", str(task['start_pose'][0]), str(task['start_pose'][1]),
            "--mode", task['mode']
        ]
        
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error running task: {e}")
            # Optional: stop or continue? Continuing is usually safer for batch jobs.
            continue

if __name__ == "__main__":
    main()

