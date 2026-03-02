
## Simple Gym-like environment for KTH dataset
import numpy as np
import os 
import cv2
import time
from omegaconf import OmegaConf
import hydra 
import torch 
from torchvision.transforms import ToTensor, Resize, Compose
import pyastar2d    
import json
import yaml
from skimage.measure import block_reduce
import albumentations as A
import traceback
import argparse
from pdb import set_trace as bp
from collections import deque
from queue import PriorityQueue


import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
root_path = os.path.dirname(script_dir)
lama_path = os.path.join(root_path, 'lama')
sys.path.insert(0, lama_path)
sys.path.append(root_path)

from lama_pred_utils import load_lama_model, visualize_prediction, get_lama_transform, convert_obsimg_to_model_input
import simple_mask_utils as smu
import sim_utils
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def update_mission_status(start_time, cur_step, mission_complete, fail_reason, mission_status_save_path):
    mission_status = {}
    mission_status['start_time'] = start_time
    mission_status["cur_step"] = cur_step
    mission_status["mission_complete"] = mission_complete
    mission_status["fail_reason"] = fail_reason
    mission_status["last_exp_time_s"] = time.time() - mission_status['start_time']

    with open(mission_status_save_path, 'w') as f:
        json.dump(mission_status, f)
        
def run_exploration_comparison_for_map(args):
    """Top-level function that calls run_exploration_for_map when needing comparison.
    Essentially runs exploration for each mode with same start pose. 
    """
    
    # split args into variables
    map_folder_path = args['map_folder_path']
    models_list = args['models_list']
    lama_model = args['lama_model']
    lama_map_transform = args['lama_map_transform']
    pred_vis_configs = args['pred_vis_configs']
    lidar_sim_configs = args['lidar_sim_configs']
    start_pose = args['start_pose']
    modes_to_test = args['modes_to_test']
    unknown_as_occ = args['unknown_as_occ']
    use_distance_transform_for_planning = args['use_distance_transform_for_planning']
    use_preset_frontiers = args['use_preset_frontiers']
    upen_config  = args['upen_config']
    print("Running exploration comparison for map: ", map_folder_path)
    
    # Load in occupancy map and valid space map
    map_occ_npy_path = os.path.join(map_folder_path, 'occ_map.npy')
    #map_occ_npy_path = os.path.join(map_folder_path, 'occ_map_fixed.npy')
    assert os.path.exists(map_occ_npy_path), "Occupancy map path does not exist: {}".format(map_occ_npy_path)
    map_valid_space_npy_path = os.path.join(map_folder_path, 'valid_space.npy')
    #map_valid_space_npy_path = os.path.join(map_folder_path, 'valid_space_fixed.npy')
    assert os.path.exists(map_valid_space_npy_path), "Valid space map path does not exist: {}".format(map_valid_space_npy_path)
    
    
    block_size_pix = args.get('block_size_pix', 2)
    occ_map, validspace_map = sim_utils.get_kth_occ_validspace_map(map_occ_npy_path, map_valid_space_npy_path, block_size_pix=block_size_pix)
    map_name = os.path.dirname(map_occ_npy_path)
    

        
    # Sample start pose 
    if start_pose is None:
        buffer_start_pose = 2 # pixels  # TODO: hydra
        # smu.visualize_sampled_free_positions_given_buffer(occ_map, validspace_map, buffer_start_pose, num_samples=1000)
        start_pose = smu.sample_free_position_given_buffer(occ_map, validspace_map, buffer_start_pose)
        assert start_pose is not None, "Could not sample start pose"
        # print("Sampled start pose: ", start_pose)

    plt.imshow(occ_map)
    plt.scatter(start_pose[1], start_pose[0], c='r', s=10, marker='*')
    plt.title('GT Map (Red: Start Pose)')
    plt.savefig('gt_map.png')
    plt.close()
    # plt.show()

    # If use preset frontiers, get the preset frontiers from a GUI
    if use_preset_frontiers:
        # Initialize a list to store click coordinates
        click_coordinates = []

        # Define the event handler for mouse clicks
        def onclick(event):
            ix, iy = event.xdata, event.ydata
            if ix is not None and iy is not None:  # Check if the click was inside the plot
                print(f'x = {ix}, y = {iy}')
                click_coordinates.append((int(iy), int(ix)))

                # Optionally, mark the clicked point on the map for visual feedback
                ax.plot(ix, iy, 'ro')
                fig.canvas.draw()

        # Set up the plot
        fig, ax = plt.subplots()
        cid = fig.canvas.mpl_connect('button_press_event', onclick)
        ax.imshow(occ_map, cmap='gray', interpolation='none')
        ax.scatter(start_pose[1], start_pose[0], c='r', marker='*')
        ax.set_title("Click to Select Frontier Points")
        plt.show()

        # Disconnect the event handler to stop receiving click events
        fig.canvas.mpl_disconnect(cid)

        # The collected click coordinates can now be used as preset frontiers
        preset_frontiers = np.array(click_coordinates)
        print("Preset Frontiers:", preset_frontiers)
    else:
        preset_frontiers = None
        
    # get overall experiment name
    # exp_title based on start time YYYYMMDD_HHMMSS, and name of map
    folder_name = os.path.basename(map_name)
    comp_exp_title = time.strftime("%Y%m%d_%H%M%S") + '_' + folder_name + '_' + str(start_pose[0]) + '_' + str(start_pose[1])
        
        
    for mode in modes_to_test:
        run_exploration_for_map(occ_map, comp_exp_title, models_list, lama_model, lama_map_transform, pred_vis_configs, lidar_sim_configs, mode, start_pose, unknown_as_occ, \
            use_distance_transform_for_planning=use_distance_transform_for_planning, 
            use_preset_frontiers=use_preset_frontiers, preset_frontiers=preset_frontiers, upen_config=upen_config)
    
def is_locked_frontier_center_valid(locked_frontier_center, occ_grid_pyastar, cur_pose, collect_opts, pixel_per_meter):
    if locked_frontier_center is None:
        return False
    if occ_grid_pyastar[locked_frontier_center[0], locked_frontier_center[1]] == np.inf:
        # print("Locked frontier center is occupied!")
        return False
    if np.linalg.norm(locked_frontier_center - cur_pose) < collect_opts.cur_pose_dist_threshold_m * pixel_per_meter:
        # print("Unlocked frontier center!")
        return False
    return True

def determine_local_planner(mode):
    if mode == 'upen':
        return 'astar'
    elif mode in ['nearest', 'visvar', 'visvarsubsample', 'visunk', 'obsunk', 'onlyvar', 'onlyvarsubsample', 'onlyvarsmall', 'onlyvarsubsamplesmall', 'visgtvarsubsample', 'visgtvar', 'visgtunk', 'visvarsubsampleprob','visunkprob']:
        return 'astar'
    elif mode == 'hector' or mode == 'hectoraug':
        return 'gradient'
    else:
        raise ValueError("Invalid mode: {}".format(mode))
    
def get_lama_padding_transform():
    lama_padding_transform = A.PadIfNeeded(min_height=None, min_width=None, pad_height_divisor=16, pad_width_divisor=16, border_mode=cv2.BORDER_CONSTANT, value=0) # TODO: move this elsewhere
    return lama_padding_transform

def get_padded_obs_map(obs_map):
    lama_padding_transform = get_lama_padding_transform()
    padded_obs_map = lama_padding_transform(image=obs_map)['image']
    return padded_obs_map

def get_padded_gt_map(gt_map):
    lama_padding_transform = get_lama_padding_transform()
    padded_gt_map = lama_padding_transform(image=gt_map)['image']
    return padded_gt_map

def gradient_planner(cur_pose, cost_transform_map):
    """Gradient planner that goes to the neighbor with the steepest (negative) gradient. For Hector Explorer baseline.

    Args:
        cur_pose (_type_): current pose
        cost_transform_map (_type_): cost map to check gradient on

    Returns:
        next_pose: next pose to get to
    """
    
    # Find next pose (neighbor with the steepest gradient)
    neighbor_inds = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]]) #, [1, 1], [1, -1], [-1, 1], [-1, -1]])
    # neighbor_inds = np.array([[0, 1], [0, -1], [1, 0], [-1, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]])
    cur_query_pose = np.array([cur_pose[0], cur_pose[1]])
    cur_max_grad = np.inf 
    
    # Find the neighbor with the most negative gradient, use it as next pose
    grad_list = []
    for neighbor_ind in neighbor_inds:
        neighbor_pose = cur_query_pose + neighbor_ind
        grad_to_neighbor = cost_transform_map[neighbor_pose[0], neighbor_pose[1]] - cost_transform_map[cur_query_pose[0], cur_query_pose[1]]
        grad_list.append(grad_to_neighbor)
        if grad_to_neighbor < cur_max_grad:
            cur_max_grad = grad_to_neighbor
            next_pose = neighbor_pose
    return next_pose

def get_pred_maputils_from_viz(viz_map):
    pred_maputils = np.zeros((viz_map.shape[0], viz_map.shape[1]))
    pred_maputils[viz_map[:,:,0] > 128] = 1 # occ
    return pred_maputils

def get_lama_pred_from_obs(cur_obs_img, lama_model, lama_map_transform, device):
    """Get LAMA prediction using model from obs

    Args:
        cur_obs_img (_type_): _description_
        lama_model (_type_): _description_
        lama_map_transform (_type_): _description_
        device (_type_): _description_

    Returns:
        _type_: _description_
    """
    # LAMA prediction code (trained with all train buildings)
    cur_obs_img_3chan = np.stack([cur_obs_img, cur_obs_img, cur_obs_img], axis=2)
    input_lama_batch, lama_mask = convert_obsimg_to_model_input(cur_obs_img_3chan, lama_map_transform, device)
    lama_pred_alltrain = lama_model(input_lama_batch)
    lama_pred_alltrain_viz = visualize_prediction(lama_pred_alltrain, lama_mask)
    
    return cur_obs_img_3chan, input_lama_batch, lama_mask, lama_pred_alltrain, lama_pred_alltrain_viz    

def get_hector_exploration_transform_map(occgrid, frontiers, init_cost, mode, infogain_val_list, info_gain_weight):
    
    # Check that correct mode is used
    if mode == 'hector':
        assert(infogain_val_list is None), "init_frontier_value must be None for hector mode"
    elif mode == 'hectoraug':
        assert(len(infogain_val_list) == len(frontiers)), "init_frontier_value must be the same length as frontiers for hector aug"
        
    # If mode is augmented hector, we calculate the info_gain_cost from info_gain_value
    if mode == 'hectoraug':
        max_infogain = np.max(infogain_val_list)
        infogain_cost_list = []
        for infogain_val in infogain_val_list:
            # https://github.com/rakeshshrestha31/hector_navigation/blob/a211fca5926c1bdf00d71e9f6db8899fc11e7a58/hector_exploration_planner/src/hector_exploration_planner.cpp#L540
            infogain_cost_list.append(int(info_gain_weight * (np.sqrt(max_infogain) - np.sqrt(infogain_val))))
        
    
    # Do BFS to get the exploration transform map, queue initialized with frontiers
    cost_map =  np.full_like(occgrid, np.inf)
    
    
    
    # Initialize a queue for BFS, and initialize the cost map with the frontier costs
    queue = PriorityQueue()
    for frontier_i, frontier in enumerate(frontiers):
        queue.put((0, (frontier[0], frontier[1])))
        if mode == 'hector':
            cost_map[frontier[0], frontier[1]] = 0 # Initialize frontier cost to 0, as it is a distance transform where frontiers are the goals
        elif mode == 'hectoraug':
            cost_map[frontier[0], frontier[1]] = infogain_cost_list[frontier_i] # Initialize frontier cost to infogain value
        else:
            raise ValueError("Invalid mode: {}".format(mode))

    neighbors = [[1, 0], [-1, 0], [0, 1], [0, -1]]

    # Perform BFS
    count = 0
    while not queue.empty():

        cur_ind = queue.get()[1]
        
        # Current cost of this cell
        cur_cost = cost_map[cur_ind[0], cur_ind[1]]
        for neighbor in neighbors:
            new_x = cur_ind[0] + neighbor[0]
            new_y = cur_ind[1] + neighbor[1]
            
            # Check if the neighbor is within bounds and is a free space (not an obstacle or unknown cell)
            if 0 <= new_x < cost_map.shape[0] and 0 <= new_y < cost_map.shape[1] and (occgrid[new_x, new_y] == 0):
                new_cost = (cur_cost + 1) + init_cost[new_x, new_y]  # Distance to neighbor is 1 more than current
                
                # If the neighbor has not been visited or the new distance is shorter
                if cost_map[new_x, new_y] > new_cost:
                    cost_map[new_x, new_y] = new_cost
                    queue.put((new_cost, (new_x, new_y)))
        count += 1
    return cost_map
    
    
def reselect_frontier_from_frontier_region_centers(frontier_region_centers, total_cost,t , start_exp_time, mission_status_save_path):
    frontier_selected = False

    frontier_region_centers = np.delete(frontier_region_centers, np.argmin(total_cost), axis=0)
    if len(frontier_region_centers) == 0:
        mission_failed = True
        update_mission_status(start_time=start_exp_time, cur_step=t, mission_complete=False, fail_reason="frontier_region_centers", mission_status_save_path=mission_status_save_path)
        
        return frontier_selected, None, None, None 
    
    total_cost = np.delete(total_cost, np.argmin(total_cost), axis=0)
    locked_frontier_center = frontier_region_centers[np.argmin(total_cost)]
    # print("New locked frontier center is: ", locked_frontier_center)
    frontier_selected = True
    return frontier_selected, locked_frontier_center, frontier_region_centers, total_cost

def run_exploration_for_map(occ_map, exp_title, models_list,lama_alltrain_model, lama_map_transform,  pred_vis_configs, lidar_sim_configs, mode, \
    start_pose, unknown_as_occ, use_distance_transform_for_planning, \
        use_preset_frontiers=False, preset_frontiers=None, upen_config=None):
    try: 
        print("exp_title:", exp_title)
        start_exp_time = time.time()
        # Constants
        pixel_per_meter = lidar_sim_configs['pixel_per_meter']
        
        # Get boolean for frontier scoring 
        use_model = determine_use_model(mode)


        ## Planner setup (Mapper, Planner)
        mapper = sim_utils.Mapper(occ_map, lidar_sim_configs, use_distance_transform_for_planning=use_distance_transform_for_planning)
        if mode != 'upen':
            frontier_planner = sim_utils.FrontierPlanner(score_mode=mode)


        # Create a new directory for experiment/exp_title
        exp_title = exp_title + '_' + mode
        exp_dir = os.path.join(output_root_dir, exp_title)
        if not os.path.exists(exp_dir):
            os.makedirs(exp_dir)

        # Create subdirectory (global_obs, global_viz, run_viz) and save paths
        global_obs_dir = os.path.join(exp_dir, 'global_obs')
        global_viz_dir = os.path.join(exp_dir, 'global_viz')
        run_viz_dir = os.path.join(exp_dir, 'run_viz')
        for dir_path in [global_obs_dir, global_viz_dir, run_viz_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
        gt_map_save_path = os.path.join(exp_dir, 'gt_map.png')
        odom_npy_save_path = os.path.join(exp_dir, 'odom.npy')


        # Visualization Setup 
        plt_row =2
        plt_col = 3
        fig, ax = plt.subplots(plt_row, plt_col, figsize=(20, 10))
        ax_flatten = ax.flatten()
        ax_gt = ax_flatten[0]
        ax_obs = ax_flatten[1]
        #ax_frontier = ax_flatten[2]
        ax_pred = ax_flatten[2]
        ax_pred_var = ax_flatten[3]
        ax_reduced_var = ax_flatten[4]
        ax_mean_map = ax_flatten[5]
        pred_maputils = None
        var_map = None
        mean_map = None
        lama_reduced_pred_var = None 
        padded_gt_map = None
        #ax_pred_lama_list = []
        #for model_i in range(len(models_list)):
        #    ax_pred_lama_list.append(ax_flatten[5+model_i])
        #ax_pred_lama_var = ax_flatten[5 + len(models_list)]
        #ax_min_flooded_grid = ax_flatten[6 + len(models_list)]
        #ax_max_flooded_grid = ax_flatten[7 + len(models_list)]

        # Initialize mission status save path
        mission_status_save_path = os.path.join(exp_dir, 'mission_status.json')
        mission_failed = False
        update_mission_status(start_time=start_exp_time, cur_step=0, mission_complete=False, fail_reason="", mission_status_save_path=mission_status_save_path)

        ## Main Loop 
        # Initial observation (similar to env.reset in gym)
        cur_pose = start_pose
        mapper.observe_and_accumulate_given_pose(cur_pose)
        ind_to_move_per_step = 3
        # Keep track of the pose list
        pose_list = np.atleast_2d(cur_pose) # Assumes last pose is the current pose

        pd_size = 200
        #small offset between obs-map and lama prediction
        gt_h, gt_w = mapper.gt_map.shape[0],mapper.gt_map.shape[1]
        pad_h = gt_h%16
        pad_w = gt_w%16
        if pad_h == 0:
            pad_h1 = 0
            pad_h2 = 0
        else:
            pad_h1 = int((16-pad_h)/2)
            pad_h2 = 16-pad_h - pad_h1
        if pad_w == 0:
            pad_w1 = 0
            pad_w2 = 0
        else:
            pad_w1 = int((16-pad_w)/2)
            pad_w2 = 16-pad_w - pad_w1


        ## Initial saves (gt_map, pose_list)
        # Save gt_map
        cv2.imwrite(gt_map_save_path, smu.convert_01_single_channel_to_0_255_3_channel(mapper.gt_map))
        # Save pose_list
        np.save(odom_npy_save_path, pose_list)

        locked_frontier_center = None
        
        if use_preset_frontiers: 
            locked_frontier_center = preset_frontiers[0]
            frontier_region_centers = preset_frontiers
            frontier_region_centers_unscored = frontier_region_centers
            filtered_map = np.zeros(occ_map.shape)
            num_large_regions = 0
            viz_min_flooded_grid = None
            viz_most_flooded_grid = None
            # Increment total cost such that we are going to the earlier ones first 
            frontier_cost_list = np.arange(len(frontier_region_centers))
        ## Main Loop (detects frontiers, goes to closest frontier, observes, accumulates obs    )
        for t in range(collect_opts.mission_time):
            start_mission_i_time = time.time()

            show_plt = (t % collect_opts.show_plt_freq == 0) or (t == collect_opts.mission_time - 1)
            # Frontier detection
            # if not use_preset_frontiers: # don't use preset frontiers, do exploration normally
            #     frontier_region_centers_unscored, filtered_map, num_large_regions = frontier_planner.get_frontier_centers_given_obs_map(mapper.obs_map)
            if t == 0:
                if mode != 'upen':
                    frontier_region_centers_unscored, filtered_map, num_large_regions = frontier_planner.get_frontier_centers_given_obs_map(mapper.obs_map)
            
            if mode != 'upen':
                if len(frontier_region_centers_unscored) == 0:
                    mission_failed = True
                    update_mission_status(start_time=start_exp_time, cur_step=t, mission_complete=False, fail_reason="frontier_region_no_large_region", mission_status_save_path=mission_status_save_path)
                    break
            if mode == 'hector' or mode == 'hectoraug':
                do_hector_plan = (t % 1 == 0)# Hector Explorer (baseline), repeat exploration every 1s 
                if do_hector_plan:
                    frontier_region_centers_unscored, filtered_map, num_large_regions = frontier_planner.get_frontier_centers_given_obs_map(mapper.obs_map)
                    frontier_region_centers = frontier_region_centers_unscored # Hector Explorer (baseline), there are no scores to frontiers, so we just use zeros for total costs
                    frontier_cost_list = np.zeros(len(frontier_region_centers))
                    
                    if mode == 'hectoraug':
                        hector_cur_obs_img = mapper.obs_map.copy()
                        cur_obs_img_3chan, input_lama_batch, lama_mask, lama_pred_alltrain, lama_pred_alltrain_viz = \
                            get_lama_pred_from_obs(hector_cur_obs_img, lama_alltrain_model, lama_map_transform, device)
                        pred_maputils = get_pred_maputils_from_viz(lama_pred_alltrain_viz)
                        hector_frontier_region_centers_unscored = frontier_region_centers_unscored
                        padded_obs_map = get_padded_obs_map(mapper.obs_map)
                        padded_gt_map = get_padded_gt_map(mapper.gt_map)
                        frontier_region_centers, frontier_cost_list, viz_most_flooded_grid, viz_second_most_flooded_grid, _, _ = \
                                frontier_planner.score_frontiers(hector_frontier_region_centers_unscored, cur_pose, \
                                                                pose_list, pred_maputils, pred_vis_configs, \
                                                                    obs_map=padded_obs_map, mean_map=mean_map, var_map=var_map)                           

            # print()
            # print("1. Frontier detection took {} seconds".format(np.round(time.time() - start_time, 2)))

            # Local planner setup (go to closest frontier center)
            # start_time = time.time()

            # Get inflated obs map for local planner
            occ_grid_pyastar = mapper.get_inflated_planning_maps(unknown_as_occ=unknown_as_occ)    
            if mode not in ['hector', 'hectoraug']: # Non-hector methods, uses some sort of end goal to plan towards (Frontiers or UPEN RRT goals)
                # Check if close enough to locked frontier center, if so unlock 
                if locked_frontier_center is not None:
                    # import pdb; pdb.set_trace()
                    if np.linalg.norm(locked_frontier_center - cur_pose) < collect_opts.cur_pose_dist_threshold_m * pixel_per_meter:
                        locked_frontier_center = None
                        # print("Unlocked frontier center!")


                
                if use_preset_frontiers: # pass in frontiers to go to mock exploration 
                    # pass 
                    if not is_locked_frontier_center_valid(locked_frontier_center, occ_grid_pyastar, cur_pose, collect_opts, pixel_per_meter):
                        frontier_selected, locked_frontier_center, frontier_region_centers, frontier_cost_list = reselect_frontier_from_frontier_region_centers(frontier_region_centers, frontier_cost_list, t, start_exp_time, mission_status_save_path)
                        if not frontier_selected:
                            mission_failed = True
                            update_mission_status(start_time=start_exp_time, cur_step=t, mission_complete=False, fail_reason="frontier_region_centers", mission_status_save_path=mission_status_save_path)
                            break
                else: # don't use preset frontiers, do exploration normally
                    need_new_locked_frontier = False
                    if mode == 'upen': #UPEN only
                        if locked_frontier_center is None:
                            need_new_locked_frontier = True
                        else: 
                            upen_goal_pose_freq = upen_config['goal_pose_freq']
                            at_goal_pose_freq = t % upen_goal_pose_freq == 0
                            lock_frontier_center_is_invalid = not is_locked_frontier_center_valid(locked_frontier_center, occ_grid_pyastar, cur_pose, collect_opts, pixel_per_meter)  
                            cannot_reach_frontier_center = pyastar2d.astar_path(occ_grid_pyastar, cur_pose, locked_frontier_center, allow_diagonal=False) is None
                            need_new_locked_frontier = at_goal_pose_freq \
                                or lock_frontier_center_is_invalid \
                                or cannot_reach_frontier_center
                            if need_new_locked_frontier:
                                print("UPEN: freq: {}, invalid: {}, cannot reach: {}".format(at_goal_pose_freq, lock_frontier_center_is_invalid, cannot_reach_frontier_center))
                    else:
                        # if we don't have a locked frontier to go to, find a new one
                        need_new_locked_frontier = not is_locked_frontier_center_valid(locked_frontier_center, occ_grid_pyastar, cur_pose, collect_opts, pixel_per_meter)
                                    
                    #if not is_locked_frontier_center_valid(locked_frontier_center, occ_grid_pyastar, cur_pose, collect_opts, pixel_per_meter):
                    if need_new_locked_frontier:
                        show_plt = True
                                                        
                        # Predict map -----
                        pred_maputils = None
                        var_map = None
                        mean_map = None
                        lama_reduced_pred_var = None 
                        padded_gt_map = None
                        if use_model: # TODO: change this to use learned model
                            cur_obs_img = mapper.obs_map.copy()
                            
                            # LAMA prediction code (trained with all train buildings)
                            cur_obs_img_3chan, input_lama_batch, lama_mask, lama_pred_alltrain, lama_pred_alltrain_viz = \
                                get_lama_pred_from_obs(cur_obs_img, lama_alltrain_model, lama_map_transform, device)
                            # Get ensemble prediction trained on subset
                            lama_pred_list = []
                            lama_reduced_pred_list = []
                            for model_i, model in enumerate(model_list):
                                print("predicting with model: ", model_i)
                                pred_time_start = time.time()
                                lama_pred = model(input_lama_batch)
                                print("Prediction took {} seconds".format(np.round(time.time() - pred_time_start, 2)))
                                lama_pred_viz = visualize_prediction(lama_pred, lama_mask)
                                lama_pred_onechan = lama_pred['inpainted'][0][0]
                                lama_pred_list.append(lama_pred_onechan)
                                num_pix_to_reduce_for_subsampling = 5 # TODO: move to yml
                                lama_reduced_pred = block_reduce(lama_pred_onechan.cpu().numpy(), (num_pix_to_reduce_for_subsampling, num_pix_to_reduce_for_subsampling), np.max)
                                lama_reduced_pred_list.append(torch.tensor(lama_reduced_pred).to(device))

                            
                            # Get variance across batch dimension 
                            lama_pred_list = torch.stack(lama_pred_list)
                            var_map = torch.var(lama_pred_list, dim=0)
                            lama_reduced_pred_list = torch.stack(lama_reduced_pred_list)
                            lama_reduced_pred_var = torch.var(lama_reduced_pred_list, dim=0).cpu().numpy()
                            # Resize lama_reduced_pred_var to be the same size as var_map, using nearest neighbor interpolation
                            lama_reduced_pred_var = cv2.resize(lama_reduced_pred_var, (var_map.shape[1], var_map.shape[0]), interpolation=cv2.INTER_NEAREST)
                            lama_reduced_pred_var = torch.from_numpy(lama_reduced_pred_var)
                            mean_map = np.mean(lama_pred_list.cpu().numpy(), axis=0)
                            
                                
                            
                            #TODO: move to utils
                            # TODO: just use one observation for now
                            # Get the prediction and variance in format for frontier scoring
                            pred_maputils = get_pred_maputils_from_viz(lama_pred_alltrain_viz)
                        
                        # recalculate all frontier center scores
                        padded_obs_map = get_padded_obs_map(mapper.obs_map)
                        padded_gt_map = get_padded_gt_map(mapper.gt_map)

                        if mode == 'upen': # not a frontier-based approach, but we will output UPEN RRT goal as a frontier to visit to use go to frontier logic
                            upen_path = None
                            while upen_path is None:
                                assert upen_config is not None, "upen_config must be provided in yml"
                                upen_rrt_max_iters = upen_config['rrt_max_iters']
                                upen_expand_dis = upen_config['expand_dis']
                                upen_goal_sample_rate = upen_config['goal_sample_rate']
                                upen_connect_circle_dist = upen_config['connect_circle_dist']
                                upen_rrt_num_path = upen_config['rrt_num_path']
                                upen_rrt_straight_line = upen_config['rrt_straight_line']
                                upen_reach_horizon = upen_config['reach_horizon']
                                pose_coords = torch.tensor([[[cur_pose[1], cur_pose[0]]]]).cuda() # TODO: find it why the x and y are flipped
                                planning_grid = torch.tensor(padded_obs_map).cuda()
                                # Put goal pose as the corner of the map 
                                end_pose = [planning_grid.shape[0]-20, planning_grid.shape[1]-20]
                                goal_pose_coords = torch.tensor([[[end_pose[1], end_pose[0]]]]).cuda() # TODO: check if this should be flipped
                                # goal_pose_coords = torch.tensor([[[1000, 1000]]]).cuda()


                                # MOCK ensemble that is N x 1 x 2 x 1326 x 1428, with top right corner as high variance 
                                # the third channel is the occupancy map, where 1 is occupied and 0 is free
                                # mock_ensemble_N = 2
                                # ensemble = torch.zeros((mock_ensemble_N, 1, 2, planning_grid.shape[0], planning_grid.shape[1])).cuda()
                                # ensemble[0, 0, 1, 500:700, 800:900] = 1 # right
                                # ensemble[0, 0, 1, 500:700, 500:600] = 1 # left
                                
                                occ_chan = 1
                                ensemble = torch.zeros((lama_pred_list.shape[0], 1, 2, planning_grid.shape[0], planning_grid.shape[1])).cuda()
                                ensemble[:, 0, occ_chan, :, :] = lama_pred_list
                                upen_rrt_goal, upen_rrt_best_path, upen_path_dict = upen_baseline.get_rrt_goal(pose_coords=pose_coords.clone(), goal=goal_pose_coords.clone(), grid=planning_grid, ensemble=ensemble,  
                                                                                                            rrt_max_iters=upen_rrt_max_iters, expand_dis=upen_expand_dis, goal_sample_rate=upen_goal_sample_rate, connect_circle_dist=upen_connect_circle_dist, rrt_num_path=upen_rrt_num_path,  
                                                                                                            rrt_straight_line=upen_rrt_straight_line, reach_horizon=upen_reach_horizon, upen_mode='exploration')
                                if upen_rrt_goal is not None:
                                    intermediate_goal_pose = upen_rrt_goal[0][0].cpu().numpy()
                                    intermediate_goal_pose = intermediate_goal_pose[::-1] # TODO: find it why the x and y are flipped
                                else: # Use A* to get intermediate goal
                                    print("No intermediate goal found, using A* to get intermediate goal")
                                    astar_path_to_goal = pyastar2d.astar_path(occ_grid_pyastar, cur_pose, end_pose, allow_diagonal=False)
                                    intermediate_goal_pose = astar_path_to_goal[np.min([20, len(astar_path_to_goal)-1])]
                                # Use the goal as the frontier to go to
                                locked_frontier_center = intermediate_goal_pose
                                
                                upen_path = pyastar2d.astar_path(occ_grid_pyastar, cur_pose, locked_frontier_center, allow_diagonal=False)
                        
                        else:
                            #frontier-based methods: recalculate all frontier center scores
                            frontier_region_centers_unscored, filtered_map, num_large_regions = frontier_planner.get_frontier_centers_given_obs_map(mapper.obs_map)
                            if len(frontier_region_centers_unscored) == 0:
                                mission_failed = True
                                update_mission_status(start_time=start_exp_time, cur_step=t, mission_complete=False, fail_reason="no_frontiers_mid_exploration", mission_status_save_path=mission_status_save_path)
                                break
                            frontier_region_centers, frontier_cost_list, viz_most_flooded_grid, viz_second_most_flooded_grid, _, _ = \
                                    frontier_planner.score_frontiers(frontier_region_centers_unscored, cur_pose, \
                                                                    pose_list, pred_maputils, pred_vis_configs, \
                                                                        obs_map=padded_obs_map, mean_map=mean_map, var_map=var_map)    
        
                            locked_frontier_center = frontier_region_centers[np.argmin(frontier_cost_list)]

                            while not is_locked_frontier_center_valid(locked_frontier_center, occ_grid_pyastar, cur_pose, collect_opts, pixel_per_meter):
                                frontier_selected, locked_frontier_center, frontier_region_centers, frontier_cost_list = reselect_frontier_from_frontier_region_centers(frontier_region_centers, frontier_cost_list, t, start_exp_time, mission_status_save_path)
                                if not frontier_selected:
                                    mission_failed = True
                                    update_mission_status(start_time=start_exp_time, cur_step=t, mission_complete=False, fail_reason="frontier_region_centers", mission_status_save_path=mission_status_save_path)
                                    break
                        # print("Closest frontier center distance is {} meters".format(np.linalg.norm(closest_frontier_center - cur_pose) / pixel_per_meter))
                    # print("2. Local planner setup took {} seconds".format(np.round(time.time() - start_time, 2)))

            else: # Hector Explorer Baseline, from frontier clusters (frontier region centers), make a cost map
                
                if do_hector_plan: # Do Hector cost map calculation every 1 time steps
                
                    # Get distance transform to obstacles 
                    
                    obstacle_transform_map = np.ones(mapper.obs_map.shape)
                    obs_obstacles = np.where(mapper.obs_map == 1)
                    obstacle_transform_map[obs_obstacles] = 0
                    obstacle_transform_map = cv2.distanceTransform(obstacle_transform_map.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) 
                    # Follow Eq.5 of the Hector Explorer paper 
                    obs_ramp_dist = 15 # pixels, 3m (from enhanced-exploration repo)
                    obs_min_dist = 2 # pixels, 0.4m (from enhanced-exploration repo)
                    danger_transform_map = np.zeros(mapper.obs_map.shape)
                    danger_transform_map[obstacle_transform_map < obs_ramp_dist] = (obs_ramp_dist - obstacle_transform_map[obstacle_transform_map < obs_ramp_dist]) * 5                
                    # Make a path planning distance transform map of the same size as observed map from the frontier region centers 
                    # Algo: do a BFS from frontiers and expand into free space 
                    if mode == 'hector':
                        init_frontier_value = None # Initialize to None since we are not using frontier value cost as in Hector Explorer paper
                    elif mode == 'hectoraug':
                        init_frontier_value = -1 * frontier_cost_list # Initialize to the frontier value cost as in Enhanced Exploration with Predicted Map paper. Need to negate since we want to pass in as higher information gain is higher
                    else:
                        raise ValueError("Invalid mode: {}, mode not available for getting init_frontier_value".format(mode))
                    cost_transform_map = get_hector_exploration_transform_map(mapper.obs_map, frontier_region_centers, init_cost=danger_transform_map, mode=mode, infogain_val_list=init_frontier_value, info_gain_weight=200)
  

                
            # Local planning
            chosen_local_planner = determine_local_planner(mode) # astar or gradient
            
            if chosen_local_planner == 'astar':
                path = pyastar2d.astar_path(occ_grid_pyastar, cur_pose, locked_frontier_center, allow_diagonal=False)
                while path is None:
                    frontier_selected, locked_frontier_center, frontier_region_centers, frontier_cost_list = reselect_frontier_from_frontier_region_centers(frontier_region_centers, frontier_cost_list, t, start_exp_time, mission_status_save_path)
                    if not frontier_selected:
                        mission_failed = True
                        update_mission_status(start_time=start_exp_time, cur_step=t, mission_complete=False, fail_reason="frontier_region_centers", mission_status_save_path=mission_status_save_path)
                        break
                    path = pyastar2d.astar_path(occ_grid_pyastar, cur_pose, locked_frontier_center, allow_diagonal=False)
                if mission_failed:
                    break
            
                plan_x = path[:,0]
                plan_y = path[:,1]        

                    
                # print("Got plan of length: ", len(plan_x))
                next_pose = sim_utils.psuedo_traj_controller(plan_x, plan_y, plan_ind_to_use=ind_to_move_per_step)
                # print("3. Local planning took {} seconds".format(np.round(time.time() - start_time, 2)))
            elif chosen_local_planner == 'gradient':
                # Given current pose, find the steepest gradient direction to go in
                for _ in range(ind_to_move_per_step): # Move the same steps as psuedo_traj_controller + A*. Need to do a for loop since gradient planner is one-step planning
                    next_pose = gradient_planner(cur_pose, cost_transform_map=cost_transform_map) 
                    cur_pose = next_pose
            else:
                raise ValueError("Invalid local planner: {}".format(chosen_local_planner))

            # Visualize
            start_time = time.time()
            if show_plt: 
                for a in ax.flatten():
                    a.clear()

                # make a general map kwarg that is gray cmap
                map_kwargs = {
                    'cmap': 'gray',
                    'vmin': 0,
                    'vmax': 1,
                }
                ax_gt.imshow(mapper.gt_map[pd_size:-pd_size,pd_size:-pd_size], **map_kwargs)
                if pose_list is not None:
                    ax_gt.plot(pose_list[:, 1]-pd_size, pose_list[:, 0]-pd_size, c='r', alpha=0.5)
                    ax_gt.scatter(pose_list[-1, 1]-pd_size, pose_list[-1, 0]-pd_size, c='g', s=10, marker='*')
                if mode != 'upen':
                    # if frontier cost list is all zeros, make it red
                    if frontier_cost_list is not None and np.all(frontier_cost_list == 0):
                        frontier_colors = 'r'
                    else:
                        frontier_colors = -frontier_cost_list
                    ax_gt.scatter(np.array(frontier_region_centers)[:, 1]-pd_size, np.array(frontier_region_centers)[:, 0]-pd_size, c=frontier_colors, s=10, marker='x',cmap='plasma')
                ax_gt.set_title('GT Map')
                # print("3a. Visualizing GT Map took {} seconds".format(np.round(time.time() - start_time, 2)))

                ax_obs.imshow(mapper.obs_map[pd_size:-pd_size,pd_size:-pd_size], **map_kwargs)
                if pose_list is not None:
                    ax_obs.plot(pose_list[:, 1]-pd_size, pose_list[:, 0]-pd_size, c='r', alpha=0.5)
                    ax_obs.scatter(pose_list[-1, 1]-pd_size, pose_list[-1, 0]-pd_size, c='g', s=10, marker='*')
                if mode not in ['upen', 'hector', 'hectoraug']: # UPEN and Hector do not have locked frontiers
                    ax_obs.scatter(locked_frontier_center[1]-pd_size, locked_frontier_center[0]-pd_size, c='yellow', s=10)
                ax_obs.scatter(cur_pose[1]-pd_size, cur_pose[0]-pd_size, c='r', s=5, marker='x')
                ax_obs.scatter(next_pose[1]-pd_size, next_pose[0]-pd_size, c='g', s=5, marker='x')
                if mode not in ['hector', 'hectoraug']: # Hector does not have path planning
                    ax_obs.scatter(plan_y-pd_size, plan_x-pd_size, c='b', s=1, marker='x')

                if mode not in ['upen', 'hector']: # UPEN and Hector are not a frontier planner
                    if viz_second_most_flooded_grid is not None:
                        second_most_flooded_grid = viz_second_most_flooded_grid[pd_size:-pd_size,pd_size:-pd_size]
                        second_flooded_ind = np.where(second_most_flooded_grid==True)
                        ax_obs.scatter(second_flooded_ind[1]-pad_w1,second_flooded_ind[0]-pad_h1,c='c',s=1,alpha=0.05)

                    if viz_most_flooded_grid is not None:
                        most_flooded_grid = viz_most_flooded_grid[pd_size:-pd_size,pd_size:-pd_size]
                        flooded_ind = np.where(most_flooded_grid==True)
                        ax_obs.scatter(flooded_ind[1]-pad_w1,flooded_ind[0]-pad_h1,c='r',s=1,alpha=0.05)


                ax_obs.set_title('Observed Map \n(yellow is nearest frontier, \nred is current pose, \ngreen is next pose)')
                # print("3b. Visualizing Observed Map took {} seconds".format(np.round(time.time() - start_time, 2)))

                # # Display the frontier regions
                #ax_frontier.imshow(filtered_map[pd_size:-pd_size,pd_size:-pd_size], cmap='gray')
                #ax_frontier.scatter(np.array(frontier_region_centers)[:, 1]-pd_size, np.array(frontier_region_centers)[:, 0]-pd_size, c=-total_cost, s=10, marker='x',cmap='plasma')
                #ax_frontier.scatter(cur_pose[1]-pd_size, cur_pose[0]-pd_size, c='b', s=10)
                #ax_frontier.scatter(locked_frontier_center[1]-pd_size, locked_frontier_center[0]-pd_size, c='yellow', s=10, marker='o')
                #ax_frontier.set_title('Frontier Regions \n(yellow is nearest), # regions: {}'.format(num_large_regions))
                # print("3c. Visualizing Frontier Regions took {} seconds".format(np.round(time.time() - start_time, 2)))

                # # Display the predictions
                if pred_maputils is not None:
                    ax_pred.imshow(lama_pred_alltrain_viz[pd_size:-pd_size,pd_size:-pd_size])
                    ax_pred.set_title('Predicted Map')
                    
                    if mode not in ['hectoraug']: # Hector aug does not have variance

                        ax_pred_var.imshow(var_map[pd_size:-pd_size,pd_size:-pd_size].cpu().numpy(), vmin=0, vmax=0.3)
                        ax_pred_var.set_title('Predicted Map Variance')
                        
                        # for model_i in range(len(models_list)):
                        #     ax_pred_lama_list[model_i].imshow(lama_pred_list[model_i].cpu().numpy())
                        #     ax_pred_lama_list[model_i].set_title('LAMA {}'.format(model_i))                
                        ax_reduced_var.imshow(lama_reduced_pred_var[pd_size:-pd_size,pd_size:-pd_size].cpu().numpy(), vmin=0, vmax=0.3)
                        ax_reduced_var.set_title('LAMA Variance (reduced)')

                        if mean_map is not None:
                            ax_mean_map.imshow(mean_map[pd_size:-pd_size,pd_size:-pd_size])
                            ax_mean_map.set_title('Mean Map of Prediction Ensembles')

                            if mode != 'upen':
                                if viz_second_most_flooded_grid is not None:
                                    second_most_flooded_grid = viz_second_most_flooded_grid[pd_size:-pd_size,pd_size:-pd_size]
                                    second_flooded_ind = np.where(second_most_flooded_grid==True)
                                    ax_mean_map.scatter(second_flooded_ind[1],second_flooded_ind[0],c='c',s=1,alpha=0.05)

                                if viz_most_flooded_grid is not None:
                                    most_flooded_grid = viz_most_flooded_grid[pd_size:-pd_size,pd_size:-pd_size]
                                    flooded_ind = np.where(most_flooded_grid==True)
                                    ax_mean_map.scatter(flooded_ind[1],flooded_ind[0],c='r',s=1,alpha=0.05)

                if mode in ['hector', 'hectoraug']:
                    ax_mean_map.imshow(cost_transform_map[pd_size:-pd_size,pd_size:-pd_size], cmap='gray')
                    ax_mean_map.set_title('Cost Transform Map')
                # # Display the flood fill
                # if viz_min_flooded_grid is not None:
                #     ax_min_flooded_grid.imshow(viz_min_flooded_grid)
                #     ax_min_flooded_grid.set_title('Min Frontier Val')
                # if viz_most_flooded_grid is not None:
                #     ax_max_flooded_grid.imshow(viz_most_flooded_grid)
                #     ax_max_flooded_grid.set_title('Most Frontier Val')

                plt.tight_layout()
                # plt.show()
                # plt.pause(0.001)
                
                # fig name include experiment title and time step
                print("saving fig:", t)
                plt.savefig(run_viz_dir + '/{}_{}.png'.format(exp_title, str(t).zfill(8)))
                # print("3d. Visualizing took {} seconds".format(np.round(time.time() - start_time, 2)))
                # import pdb; pdb.set_trace() 
                # print("4. Visualizing took {} seconds".format(np.round(time.time() - start_time, 2)))
                show_plt = False

            # Save obs map and pose list 
            # Save obs map 
            cv2.imwrite(global_obs_dir + '/{}.png'.format(str(t).zfill(8)), smu.convert_01_single_channel_to_0_255_3_channel(mapper.obs_map))
            # Save pose list
            np.save(odom_npy_save_path, pose_list)
            
            # # Go to next pose
            # start_time = time.time()
            cur_pose = next_pose
            if mapper.gt_map[cur_pose[0], cur_pose[1]] == 1:
                print("Hit wall!")
                mission_failed = True
                update_mission_status(start_time=start_exp_time, cur_step=t, mission_complete=False, fail_reason="hit_wall", mission_status_save_path=mission_status_save_path)
                break
            pose_list = np.concatenate([pose_list, np.atleast_2d(cur_pose)], axis=0)
            # # Observation: Get instant observation and accumulate
            mapper.observe_and_accumulate_given_pose(cur_pose)
            # print("5. Accumulating obs took {} seconds".format(np.round(time.time() - start_time, 2)))

            # Save current mission status 
            update_mission_status(start_time=start_exp_time, cur_step=t, mission_complete=False, fail_reason="", mission_status_save_path=mission_status_save_path)
            # if (t % 99) == 0:
            print("Total time for step {} is {} seconds".format(t, np.round(time.time() - start_mission_i_time, 2)))

        #TODO:  Save final mission status 
        if mission_failed:
            # Don't update mission status if it's already failed
            print("\033[91mMission failed for {}!\033[0m".format(exp_title))

        else:
            update_mission_status(start_time=start_exp_time, cur_step=t, mission_complete=True, fail_reason="", mission_status_save_path=mission_status_save_path)
            print("\033[94mMission complete for {}!\033[0m".format(exp_title))
    except Exception as e:
        print("\033[93mMission failed with exception for {}!\033[0m".format(exp_title))
        print(e)
        # print the exception and line number 
        print(traceback.format_exc())
        update_mission_status(start_time=start_exp_time, cur_step=t, mission_complete=False, fail_reason=str(e), mission_status_save_path=mission_status_save_path)

def get_options_dict_from_yml(config_name):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    hydra_config_dir_path = os.path.join(os.path.dirname(script_dir), 'configs')
    print(hydra_config_dir_path)
    with hydra.initialize_config_dir(config_dir=hydra_config_dir_path, version_base=None):
        cfg = hydra.compose(config_name=config_name)
    options_dict = OmegaConf.to_container(cfg)
    options = OmegaConf.create(options_dict)
    return options

def determine_use_model(mode):
    possible_mode_list = 'obsunk', 'visunk', 'visvar', 'visvarsubsample', 'nearest', 'onlyvar', 'onlyvarsmall', 'onlyvarsubsample', \
        'onlyvarsubsamplesmall', 'visgtvarsubsample', 'visgtvar', 'visgtunk', 'visvarsubsampleprob', 'visunkprob', 'upen', 'hector', 'hectoraug'
    assert mode in possible_mode_list, "mode must be one of {}".format(possible_mode_list)
    if mode == 'visunk' or mode == 'visunkprob':
        use_model = True
    elif mode == 'visvar':
        use_model = True
    elif mode == 'visvarsubsample' or mode == 'visvarsubsampleprob':
        use_model = True
    elif mode == 'visgtvarsubsample':
        use_model = True 
    elif mode == 'visgtvar':
        use_model = True 
    elif mode == 'visgtunk':
        use_model = True 
    elif mode == 'onlyvar':
        use_model = True 
    elif mode == 'onlyvarsmall':
        use_model = True
    elif mode == 'onlyvarsubsample':
        use_model = True
    elif mode == 'onlyvarsubsamplesmall':
        use_model = True
    elif mode == 'obsunk':
        use_model = False
    elif mode == 'nearest':
        use_model = False
    elif mode == 'upen':
        use_model = True
    elif mode == 'hector':
        use_model = False
    elif mode == 'hectoraug':
        use_model = True
    else:
        raise NotImplementedError
    return use_model

if __name__ == '__main__':
    data_collect_config_name = 'local-data-collect.yaml'
    output_subdirectory_name = 'data_collect_for_lama'

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=data_collect_config_name, help='Config YAML filename')
    parser.add_argument('--collect_world_list', nargs='+', help='List of worlds to collect data from')
    parser.add_argument('--start_pose', nargs='+', help='List of start pose')
    parser.add_argument('--num_data', type=int, help='Override num_data_per_world')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_path = os.path.dirname(script_dir)

    collect_opts = get_options_dict_from_yml(args.config)

    if args.collect_world_list is not None:
        collect_opts.collect_world_list = args.collect_world_list
    if args.start_pose is not None:
        start_pose = []
        for pose_elem in args.start_pose:
            start_pose.append(int(pose_elem))
        collect_opts.start_pose = start_pose
    if args.num_data is not None:
        collect_opts.num_data_per_world = args.num_data

    # Map folder: use kth_map_folder_path from config, fallback to kth_test_maps/
    if hasattr(collect_opts, 'kth_map_folder_path') and collect_opts.kth_map_folder_path is not None:
        kth_map_folder_path = collect_opts.kth_map_folder_path
    else:
        kth_map_folder_path = os.path.join(root_path, 'kth_test_maps')

    kth_map_paths = sorted(os.listdir(kth_map_folder_path))

    if collect_opts.collect_world_list is not None:
        kth_map_paths_collect = []
        for folder_name in kth_map_paths:
            if folder_name in collect_opts.collect_world_list:
                kth_map_paths_collect.append(folder_name)
        kth_map_paths = kth_map_paths_collect

    if hasattr(collect_opts, 'test_world_only') and collect_opts.test_world_only:
        train_test_world_split_path = os.path.join(root_path, collect_opts.train_test_world_split_path)
        with open(train_test_world_split_path) as f:
            train_test_world_split_dict = json.load(f)
        kth_map_paths = [p for p in kth_map_paths if p in train_test_world_split_dict['testing_worlds']]

    kth_map_folder_paths = [os.path.join(kth_map_folder_path, p) for p in kth_map_paths] * collect_opts.num_data_per_world

    output_root_dir = os.path.join(root_path, collect_opts.output_folder_name, output_subdirectory_name)
    if not os.path.exists(output_root_dir):
        os.makedirs(output_root_dir)

    print(f"Map folder: {kth_map_folder_path}")
    print(f"Maps to process: {len(kth_map_paths)}")
    print(f"Total runs: {len(kth_map_folder_paths)} ({len(kth_map_paths)} maps x {collect_opts.num_data_per_world} repeats)")
    print(f"Modes: {collect_opts.modes_to_test}")
    print(f"Output: {output_root_dir}")

    model_list = []
    lama_model = None
    lama_map_transform = None
    needs_model = any(determine_use_model(m) for m in collect_opts.modes_to_test)

    if needs_model:
        device = collect_opts.lama_device
        print(f"Using device: {device}")

        if hasattr(collect_opts, 'ensemble_folder_name') and collect_opts.ensemble_folder_name is not None:
            ensemble_folder_path = os.path.join(root_path, 'pretrained_models', collect_opts.ensemble_folder_name)
            ensemble_model_dirs = sorted(os.listdir(ensemble_folder_path))
            for ensemble_model_dir in ensemble_model_dirs:
                ensemble_model_path = os.path.join(ensemble_folder_path, ensemble_model_dir)
                model = load_lama_model(ensemble_model_path, device=collect_opts.lama_device)
                print("Loaded model: ", ensemble_model_dir)
                model_list.append(model)

        if hasattr(collect_opts, 'big_lama_model_folder_name') and collect_opts.big_lama_model_folder_name is not None:
            big_lama_path = os.path.join(root_path, 'pretrained_models', collect_opts.big_lama_model_folder_name)
            lama_model = load_lama_model(big_lama_path, device=collect_opts.lama_device)
            lama_map_transform = get_lama_transform(collect_opts.lama_transform_variant, collect_opts.lama_out_size)
    else:
        print("Skipping LAMA model loading (nearest mode does not require models)")

    use_preset_frontiers = getattr(collect_opts, 'use_preset_frontiers', False)
    block_size_pix = getattr(collect_opts, 'block_size_pix', 2)

    run_exploration_args = []
    for kth_map_folder_path_i in kth_map_folder_paths:
        args_dict = {
            'map_folder_path': kth_map_folder_path_i,
            'models_list': model_list,
            'lama_model': lama_model,
            'lama_map_transform': lama_map_transform,
            'pred_vis_configs': collect_opts.pred_vis_configs,
            'lidar_sim_configs': collect_opts.lidar_sim_configs,
            'start_pose': collect_opts.start_pose,
            'modes_to_test': collect_opts.modes_to_test,
            'unknown_as_occ': collect_opts.unknown_as_occ,
            'use_distance_transform_for_planning': collect_opts.use_distance_transform_for_planning,
            'use_preset_frontiers': use_preset_frontiers,
            'upen_config': collect_opts.upen_config,
            'block_size_pix': block_size_pix,
        }
        run_exploration_args.append(args_dict)

    for run_exploration_arg in run_exploration_args:
        run_exploration_comparison_for_map(run_exploration_arg)
