#!/usr/bin/env python3
"""
Algorithm Time Complexity Profiler for PIPE, MapEx, nbv-2d

Usage:
    python scripts/profile_algorithms.py --modes pipe mapex nbv-2d --map 50015848 --steps 100

Output: CSV with timing breakdown per algorithm phase.
"""

import argparse
import time
import numpy as np
import json
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager
import sys
import os

# Add paths
script_dir = os.path.dirname(os.path.abspath(__file__))
root_path = os.path.dirname(script_dir)
sys.path.append(root_path)
sys.path.append(script_dir)

import pyastar2d


@contextmanager
def timer(name: str, results: dict):
    """Context manager to time a code block."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    if name not in results:
        results[name] = []
    results[name].append(elapsed * 1000)  # Convert to ms


class AlgorithmProfiler:
    """Profile different exploration algorithms."""
    
    def __init__(self, map_folder: str, mode: str, num_steps: int = 100):
        self.map_folder = map_folder
        self.mode = mode
        self.num_steps = num_steps
        self.timings = defaultdict(list)
        
        # Import heavy modules here to avoid loading time in timing
        import sim_utils
        import simple_mask_utils as smu
        from lama_pred_utils import load_lama_model, get_lama_transform
        
        self.sim_utils = sim_utils
        self.smu = smu
        
        # Load map
        map_path = Path(root_path) / 'kth_test_maps' / map_folder
        occ_path = map_path / 'occ_map.npy'
        valid_path = map_path / 'valid_space.npy'
        
        self.occ_map, self.valid_map = sim_utils.get_kth_occ_validspace_map(
            str(occ_path), str(valid_path)
        )
        print(f"Loaded map: {map_folder}, shape: {self.occ_map.shape}")
        
        # Initialize components
        self.lidar_configs = {
            'pixel_per_meter': 10,
            'laser_range_m': 15,
            'num_laser': 180,
        }
        self.pred_vis_configs = {
            'pixel_per_meter': 10,
            'laser_range_m': 15,
            'num_laser': 180,
            'pathwise_index': 5,  # For PIPE
        }
        
        # Mapper
        self.mapper = sim_utils.Mapper(
            self.occ_map, 
            self.lidar_configs,
            use_distance_transform_for_planning=True
        )
        
        # Planner
        self.planner = sim_utils.FrontierPlanner(score_mode=mode)
        
        # LaMa models (lazy load)
        self.lama_model = None
        self.lama_ensemble = None
        self.device = 'cuda'
        
    def _load_lama_if_needed(self):
        """Lazy load LaMa models."""
        if self.lama_model is not None:
            return
            
        from lama_pred_utils import load_lama_model, get_lama_transform
        
        # Big LaMa
        big_lama_path = Path(root_path) / 'pretrained_models' / 'big-lama-regular'
        self.lama_model = load_lama_model(str(big_lama_path), device=self.device)
        self.lama_transform = get_lama_transform('default', 256)
        
        # Ensemble (for variance)
        ensemble_path = Path(root_path) / 'pretrained_models' / 'lama-ensemble-three'
        if ensemble_path.exists():
            self.lama_ensemble = []
            for model_dir in sorted(ensemble_path.iterdir()):
                if model_dir.is_dir():
                    model = load_lama_model(str(model_dir), device=self.device)
                    self.lama_ensemble.append(model)
            print(f"Loaded {len(self.lama_ensemble)} ensemble models")
        else:
            print("Warning: Ensemble models not found, using single model")
            self.lama_ensemble = [self.lama_model]
    
    def run_profile(self, start_pose=None):
        """Run profiling for specified number of steps."""
        
        # Sample start pose if not provided
        if start_pose is None:
            start_pose = self.smu.sample_free_position_given_buffer(
                self.occ_map, self.valid_map, buffer=2
            )
        
        cur_pose = np.array(start_pose)
        self.mapper.observe_and_accumulate_given_pose(cur_pose)
        
        pose_list = np.atleast_2d(cur_pose)
        locked_frontier = None
        
        print(f"\nProfiling {self.mode} for {self.num_steps} steps...")
        print("-" * 60)
        
        for t in range(self.num_steps):
            step_start = time.perf_counter()
            
            # 1. FRONTIER DETECTION
            with timer("frontier_detection", self.timings):
                frontiers, filtered_map, num_regions = \
                    self.planner.get_frontier_centers_given_obs_map(self.mapper.obs_map)
            
            if len(frontiers) == 0:
                print(f"Step {t}: No frontiers found. Stopping.")
                break
            
            # 2. GET INFLATED MAP (for A*)
            with timer("map_inflation", self.timings):
                occ_grid_pyastar = self.mapper.get_inflated_planning_maps(unknown_as_occ=True)
            
            # 3. LAMA PREDICTION (if needed)
            pred_map = None
            mean_map = None
            var_map = None
            
            if self.mode in ['pipe', 'mapex', 'visvar']:
                self._load_lama_if_needed()
                
                with timer("lama_prediction", self.timings):
                    import torch
                    import albumentations as A
                    import cv2
                    
                    # Prepare input
                    cur_obs = self.mapper.obs_map.copy()
                    obs_3chan = np.stack([cur_obs, cur_obs, cur_obs], axis=2)
                    
                    # Transform
                    padding = A.PadIfNeeded(
                        min_height=None, min_width=None,
                        pad_height_divisor=16, pad_width_divisor=16,
                        border_mode=cv2.BORDER_CONSTANT, value=0
                    )
                    padded = padding(image=obs_3chan)['image']
                    
                    # Convert to tensor
                    tensor = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    tensor = tensor.to(self.device)
                    mask = torch.zeros_like(tensor[:, :1])
                    
                    # Single model prediction
                    with torch.no_grad():
                        pred = self.lama_model({'image': tensor, 'mask': mask})
                        pred_map = pred['inpainted'][0, 0].cpu().numpy()
                
                # Ensemble for variance (if PIPE/MapEx)
                if self.mode in ['pipe', 'mapex'] and len(self.lama_ensemble) > 1:
                    with timer("lama_ensemble", self.timings):
                        preds = []
                        for model in self.lama_ensemble:
                            with torch.no_grad():
                                p = model({'image': tensor, 'mask': mask})
                                preds.append(p['inpainted'][0, 0])
                        
                        preds = torch.stack(preds)
                        var_map = torch.var(preds, dim=0).cpu().numpy()
                        mean_map = torch.mean(preds, dim=0).cpu().numpy()
            
            # 4. FRONTIER SCORING (algorithm-specific)
            with timer("frontier_scoring", self.timings):
                if self.mode in ['pipe', 'pw-nbv-2d']:
                    # PATHWISE: Compute A* paths first, then score along paths
                    with timer("astar_all_frontiers", self.timings):
                        path_collection = []
                        valid_frontiers = []
                        for f in frontiers:
                            path = pyastar2d.astar_path(occ_grid_pyastar, cur_pose, f, allow_diagonal=False)
                            if path is not None:
                                valid_frontiers.append(f)
                                path_collection.append(path)
                    
                    if len(valid_frontiers) > 0:
                        scored_frontiers, costs, viz1, viz2, idx1, idx2, locked_frontier = \
                            self.planner.score_frontiers_pathwise(
                                t, valid_frontiers, path_collection,
                                pred_map, self.pred_vis_configs,
                                obs_map=self.mapper.obs_map, 
                                mean_map=mean_map, 
                                var_map=var_map
                            )
                else:
                    # POINTWISE: Score at frontier centers directly
                    padded_obs = np.pad(self.mapper.obs_map, 0, mode='constant', constant_values=1)
                    scored_frontiers, costs, viz1, viz2, idx1, idx2 = \
                        self.planner.score_frontiers(
                            frontiers, cur_pose, pose_list,
                            pred_map, self.pred_vis_configs,
                            obs_map=padded_obs,
                            mean_map=mean_map,
                            var_map=var_map
                        )
                    locked_frontier = frontiers[np.argmin(costs)] if len(costs) > 0 else None
            
            # 5. A* TO BEST FRONTIER
            if locked_frontier is not None:
                with timer("astar_to_goal", self.timings):
                    path = pyastar2d.astar_path(occ_grid_pyastar, cur_pose, locked_frontier, allow_diagonal=False)
                
                if path is not None and len(path) > 3:
                    next_pose = path[3]
                else:
                    next_pose = cur_pose
            else:
                next_pose = cur_pose
            
            # 6. MOVE & OBSERVE
            with timer("observation", self.timings):
                cur_pose = next_pose
                self.mapper.observe_and_accumulate_given_pose(cur_pose)
                pose_list = np.concatenate([pose_list, np.atleast_2d(cur_pose)], axis=0)
            
            # Total step time
            step_time = (time.perf_counter() - step_start) * 1000
            self.timings["total_step"].append(step_time)
            
            # Progress
            if (t + 1) % 10 == 0:
                avg_step = np.mean(self.timings["total_step"][-10:])
                print(f"Step {t+1}/{self.num_steps}: avg={avg_step:.1f}ms, frontiers={len(frontiers)}")
        
        return self.get_summary()
    
    def get_summary(self):
        """Get timing summary statistics."""
        summary = {}
        for name, times in self.timings.items():
            if len(times) > 0:
                summary[name] = {
                    "mean_ms": np.mean(times),
                    "std_ms": np.std(times),
                    "min_ms": np.min(times),
                    "max_ms": np.max(times),
                    "total_ms": np.sum(times),
                    "count": len(times),
                }
        return summary


def print_comparison(results: dict):
    """Print comparison table."""
    print("\n" + "=" * 80)
    print("TIMING COMPARISON (all values in milliseconds)")
    print("=" * 80)
    
    # Collect all timing categories
    all_categories = set()
    for mode, summary in results.items():
        all_categories.update(summary.keys())
    
    categories = sorted(all_categories)
    
    # Header
    modes = list(results.keys())
    header = f"{'Category':<25}" + "".join([f"{m:>15}" for m in modes])
    print(header)
    print("-" * len(header))
    
    # Rows
    for cat in categories:
        row = f"{cat:<25}"
        for mode in modes:
            if cat in results[mode]:
                val = results[mode][cat]["mean_ms"]
                row += f"{val:>15.2f}"
            else:
                row += f"{'N/A':>15}"
        print(row)
    
    print("=" * 80)
    
    # Complexity Analysis
    print("\n📊 TIME COMPLEXITY ANALYSIS:")
    print("-" * 60)
    
    for mode in modes:
        s = results[mode]
        print(f"\n{mode.upper()}:")
        
        # Key operations
        frontier_time = s.get("frontier_detection", {}).get("mean_ms", 0)
        scoring_time = s.get("frontier_scoring", {}).get("mean_ms", 0)
        lama_time = s.get("lama_prediction", {}).get("mean_ms", 0)
        ensemble_time = s.get("lama_ensemble", {}).get("mean_ms", 0)
        astar_time = s.get("astar_to_goal", {}).get("mean_ms", 0)
        total_time = s.get("total_step", {}).get("mean_ms", 0)
        
        print(f"  Frontier Detection:  {frontier_time:>8.2f} ms  (O(map_size))")
        print(f"  Frontier Scoring:    {scoring_time:>8.2f} ms  (O(frontiers × rays))")
        if lama_time > 0:
            print(f"  LaMa Prediction:     {lama_time:>8.2f} ms  (O(map_size²))")
        if ensemble_time > 0:
            print(f"  LaMa Ensemble:       {ensemble_time:>8.2f} ms  (O(models × map²))")
        print(f"  A* Path Planning:    {astar_time:>8.2f} ms  (O(V log V))")
        print(f"  ---")
        print(f"  TOTAL per step:      {total_time:>8.2f} ms")


def main():
    parser = argparse.ArgumentParser(description="Profile exploration algorithms")
    parser.add_argument("--modes", nargs="+", default=["nbv-2d", "mapex", "pipe"],
                        help="Algorithms to profile")
    parser.add_argument("--map", type=str, default="50015848",
                        help="Map folder name")
    parser.add_argument("--steps", type=int, default=50,
                        help="Number of steps to profile")
    parser.add_argument("--start", type=int, nargs=2, default=None,
                        help="Start pose (row col)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file for results")
    args = parser.parse_args()
    
    results = {}
    
    for mode in args.modes:
        print(f"\n{'='*60}")
        print(f"PROFILING: {mode.upper()}")
        print(f"{'='*60}")
        
        try:
            profiler = AlgorithmProfiler(args.map, mode, args.steps)
            start_pose = tuple(args.start) if args.start else None
            summary = profiler.run_profile(start_pose)
            results[mode] = summary
        except Exception as e:
            print(f"Error profiling {mode}: {e}")
            import traceback
            traceback.print_exc()
    
    # Print comparison
    if len(results) > 0:
        print_comparison(results)
        
        # Save to file
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()


