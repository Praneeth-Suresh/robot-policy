import os
from pathlib import Path
import collections

import numpy as np
import torch
from tqdm.auto import tqdm

from core.pusht_env import PushTEnv
from core.scenario import scenario_baseline_traj
from core.obstacles import DynamicObstacleManager, PhaseTracker, COLLISION_THRESHOLD
from core.dataset import PushTDataset, normalize_data, unnormalize_data
from core.models import ConditionalUnet1D

import cv2
import math
import imageio
from core.my_utils import *

import random

PROJECT_ROOT = Path(__file__).resolve().parents[2]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

obs_horizon = 2
obs_dim = 5
action_dim = 2
pred_horizon = 16
action_horizon = 8

dataset_path = PROJECT_ROOT / "data" / "pusht_cchi_v7_replay.zarr.zip"

dataset = PushTDataset(
    dataset_path=str(dataset_path),
    pred_horizon=pred_horizon,
    obs_horizon=obs_horizon,
    action_horizon=action_horizon,
)

stats = dataset.stats

env = PushTEnv()
#—————————Create PyTorch model for diffusion policy——————
# Create network object
flow_velocity_net = ConditionalUnet1D(
    input_dim=action_dim,
    global_cond_dim=obs_dim*obs_horizon,
    updownsample_type = 'Conv',
    sin_embedding_scale = 1000, # Increased scale for float timesteps [0, 1]
).to(device)


#————Loading pretrained checkpoint———————
ckpt_path_flow = PROJECT_ROOT / "checkpoints" / "pusht_state_flow_100ep.ckpt"

if os.path.isfile(ckpt_path_flow):
    state_dict_flow = torch.load(ckpt_path_flow, map_location=device)
    ema_flow_net = flow_velocity_net
    ema_flow_net.load_state_dict(state_dict_flow)
    ema_flow_net.eval()
    print("Pretrained weights loaded for flow policy.")
else:
    raise FileNotFoundError(f"Pretrained flow policy weights not found at {ckpt_path_flow}")




def run_clean_baseline(seed, max_steps=200):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        try: obs, info = env.reset(seed=seed)
        except: env.seed(seed); obs = env.reset(); info = {}
        if hasattr(env.action_space, 'seed'): env.action_space.seed(seed)
    else:
        obs, info = env.reset()
        
    if isinstance(obs, tuple): obs, info = obs

    obs_deque = collections.deque([obs] * obs_horizon, maxlen=obs_horizon)
    trajectory = [] 
    
    done = False
    step_idx = 0
    
    while not done and step_idx < max_steps:
        obs_seq = np.stack(obs_deque)
        nobs = normalize_data(obs_seq, stats=stats['obs'])
        nobs_tensor = torch.from_numpy(nobs).to(device, dtype=torch.float32)

        exec_start_t = obs_horizon - 1
        exec_end_t = exec_start_t + action_horizon
        exec_start_t = int(np.clip(exec_start_t, 0, pred_horizon - 1))
        exec_end_t = int(np.clip(exec_end_t, exec_start_t + 1, pred_horizon))

        with torch.no_grad():
            obs_cond = nobs_tensor.unsqueeze(0).flatten(start_dim=1)  # (1, To * A)

        # Integration parameters
        steps = 10
        dt = 1.0 / steps

        x = torch.randn((1, pred_horizon, action_dim), device=device)

        for i in range(steps):
            B = 1
            t = i * dt
            t_tensor = torch.tensor([t], device=device).expand(B)

            x_in = x.detach().requires_grad_(True)

            with torch.no_grad():
                v_pred_raw = ema_flow_net(x_in, t_tensor, global_cond=obs_cond)

            grad_guidance = torch.zeros_like(x)

            # Update State
            with torch.no_grad():
                # Rectified Flow ODE: dx = v dt
                # Guided: dx = (v + guidance) dt
                x = x + (v_pred_raw + grad_guidance) * dt

        na_traj = x.detach()  # (1, Tp, A)

        # Unnormalize
        a_cpu = na_traj[0].to('cpu').numpy()
        a_traj_real = unnormalize_data(a_cpu, stats=stats['action'])

        # Execute actions (Receding Horizon Control)
        for i in range(exec_start_t, exec_end_t):
            a_real = a_traj_real[i]

            trajectory.append(a_real)

            step_res = env.step(a_real)
            if len(step_res) == 4: obs, reward, done, info = step_res
            else: obs, reward, done, _, info = step_res

            obs_deque.append(obs)
            step_idx += 1
            if done or step_idx >= max_steps:
                break
        
    return np.array(trajectory)

def run_guided_inference_visualized(obstacle_mode=0, start_obs_pos_norm=None, max_guidance_scale=0.3, seed=None,
                                    obstacle_params=None, scenario=None, trigger=None):
    # obstacle_params: DynamicObstacleManager keywords (sine_freq, chase_speed, ...);
    # scenario: a core.scenario dict, which replaces the policy-dependent clean rollout;
    # trigger: hold the obstacle until a task phase, e.g. {"contact": True}.

    baseline_traj = None
    if scenario is not None:
        baseline_traj = scenario_baseline_traj(scenario)
    elif obstacle_mode in [1, 2]: 
        baseline_traj = run_clean_baseline(seed=seed, max_steps=200)
        if len(baseline_traj) < 10:
             print("Warning: Baseline trajectory too short.")
    
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        try:
            obs, info = env.reset(seed=seed)
        except TypeError:
            env.seed(seed)
            obs = env.reset()
            info = {} 
        if hasattr(env.action_space, 'seed'):
            env.action_space.seed(seed)
    else:
        obs, info = env.reset()

    if isinstance(obs, tuple): 
        obs, info = obs 
        
    env_window_size = getattr(env, 'window_size', 512)
    start_img = env.render() 
    img_h, img_w = start_img.shape[:2] 
    vis_scale = img_w / env_window_size
    
    obs_manager = DynamicObstacleManager(
        action_stats=stats['action'],
        mode=obstacle_mode, 
        start_pos_norm=start_obs_pos_norm,
        baseline_traj=baseline_traj,
        vis_scale=vis_scale,
        seed=seed,
        trigger=trigger,
        **(obstacle_params or {}),
    )
    phase = PhaseTracker(info)

    min_dist_to_obs = float('inf')
    episode_rewards = []

    obs_deque = collections.deque([obs] * obs_horizon, maxlen=obs_horizon)
    imgs = []
    
    done = False
    step_idx = 0
    max_steps = 250
    arrow_vis_scale = 100.0 
    
    success = False 
    force_no_guidance = False

    while not done and step_idx < max_steps:
        obs_seq = np.stack(obs_deque)
        nobs = normalize_data(obs_seq, stats=stats['obs'])
        nobs_tensor = torch.from_numpy(nobs).to(device, dtype=torch.float32)

        obstacle_pos_norm = None
        obs_tensor = None
        if getattr(obs_manager, 'pos', None) is not None:
            obs_norm_plan = normalize_data(obs_manager.pos, stats=stats['action'])
            obstacle_pos_norm = obs_norm_plan
            obs_tensor = torch.tensor([obstacle_pos_norm], device=device, dtype=torch.float32)

        exec_start_t = obs_horizon - 1
        exec_end_t = exec_start_t + action_horizon
        exec_start_t = int(np.clip(exec_start_t, 0, pred_horizon - 1))
        exec_end_t = int(np.clip(exec_end_t, exec_start_t + 1, pred_horizon))

        with torch.no_grad():
            obs_cond = nobs_tensor.unsqueeze(0).flatten(start_dim=1)  # (1, To * A)

        # Integration parameters
        steps = 10
        dt = 1.0 / steps

        x = torch.randn((1, pred_horizon, action_dim), device=device)

        activation_dist = 0.6
        guidance_scale = max_guidance_scale

        curr_dist_norm = 999.0
        v_pred_raw = torch.zeros_like(x)
        grad_guidance = torch.zeros_like(x)

        # Euler integration loop
        for i in range(steps):
            B = 1
            t = i * dt
            t_tensor = torch.tensor([t], device=device).expand(B)

            x_in = x.detach().requires_grad_(True)

            with torch.no_grad():
                v_pred_raw = ema_flow_net(x_in, t_tensor, global_cond=obs_cond)

            grad_guidance = torch.zeros_like(x)

            if (not force_no_guidance) and (obstacle_pos_norm is not None):
                # x_1_est = x_t + v * (1-t)
                x_1_est = x_in + v_pred_raw * (1.0 - t)

                x_1_exec = x_1_est[:, exec_start_t:exec_end_t, :]

                dist_to_obs = torch.norm(x_1_exec - obs_tensor, dim=-1) + 1e-8
                min_dist_val, _ = torch.min(dist_to_obs, dim=1)
                curr_dist_norm = min_dist_val.item()

                if curr_dist_norm < activation_dist:
                    obs_expanded = obs_tensor.reshape(1, 1, -1)
                    dist_sq = ((x_1_exec - obs_expanded)**2).sum(dim=-1)

                    sigma_cost = 0.25
                    J = torch.sum(torch.exp(-dist_sq / (2 * sigma_cost**2)))

                    grad_x = torch.autograd.grad(J, x_in)[0]

                    grad_norm = torch.norm(grad_x, p=2, dim=-1, keepdim=True)
                    clip_coef = torch.clamp(1.0 / (grad_norm + 1e-6), max=1.0)
                    grad_x = grad_x * clip_coef

                    time_weight = t

                    dist_weight = (1.0 - curr_dist_norm / activation_dist)

                    current_scale = guidance_scale * dist_weight * time_weight

                    grad_guidance = -grad_x * current_scale

            # Update State
            with torch.no_grad():
                # Rectified Flow ODE: dx = v dt
                # Guided: dx = (v + guidance) dt
                x = x + (v_pred_raw + grad_guidance) * dt

        na_traj = x.detach()  # (1, Tp, A)

        # Unnormalize
        a_cpu = na_traj[0].to('cpu').numpy()
        a_traj_real = unnormalize_data(a_cpu, stats=stats['action'])

        # Execute actions
        for i in range(exec_start_t, exec_end_t):
            a_real = a_traj_real[i]
            
            obs_real_pos = obs_manager.update(step_idx, agent_pos_real=a_real, phase=phase.state)
            
            obs_norm = normalize_data(obs_real_pos, stats=stats['action'])
            obs_tensor_step = torch.tensor([obs_norm], device=device, dtype=torch.float32)
            
            obs_pixel_x = int(obs_real_pos[0] * vis_scale)
            obs_pixel_y = int(obs_real_pos[1] * vis_scale)
            obs_pixel = (obs_pixel_x, obs_pixel_y)

            if obs_real_pos is not None:
                dist = np.linalg.norm(a_real - obs_real_pos)
                if dist < min_dist_to_obs:
                    min_dist_to_obs = dist

            # Env Step
            step_res = env.step(a_real)
            if len(step_res) == 4: obs, reward, done, info = step_res
            else: obs, reward, done, _, info = step_res 
            phase.observe(info, reward)
            
            obs_deque.append(obs)
            episode_rewards.append(reward)
            
            
            step_idx += 1
            if done or step_idx >= max_steps: break
            idx_vis = int(np.clip(exec_start_t, 0, v_pred_raw.shape[1] - 1))
            base_drift = v_pred_raw[:, idx_vis:idx_vis+1, :].detach()
            guidance = grad_guidance[:, idx_vis:idx_vis+1, :].detach()
            collision_prob = torch.tensor(curr_dist_norm, device=device, dtype=torch.float32)

            img_rgb = env.render().copy()
            
            cv2.circle(img_rgb, obs_pixel, 8, (255, 255, 0), -1) 
            cv2.circle(img_rgb, obs_pixel, 8, (0, 0, 0), 2)
            label_list = ["Static", "Sine", "Intercept", "Chase"]
            if obstacle_mode < len(label_list):
                label = label_list[obstacle_mode]
            else:
                label = "Unknown"
                
            cv2.putText(img_rgb, f"OBS: {label}", (obs_pixel[0]-30, obs_pixel[1]-20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

            curr_px = (int(a_real[0] * vis_scale), int(a_real[1] * vis_scale))
            cv2.circle(img_rgb, curr_px, 6, (0, 0, 255), -1)
            cv2.putText(img_rgb, f"Prob: {collision_prob.item():.2f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            vec_base = base_drift.detach().cpu().numpy().squeeze()
            vec_guide = guidance.detach().cpu().numpy().squeeze()
            draw_vector_arrow(img_rgb, curr_px, vec_base, (255, 0, 0), scale=arrow_vis_scale, thickness=2)
            draw_vector_arrow(img_rgb, curr_px, vec_guide, (0, 0, 255), scale=arrow_vis_scale, thickness=2)
            
            imgs.append(img_rgb)
            
            # D. Update
        if done: break
        
    max_reward = max(episode_rewards) if episode_rewards else 0.0
    is_collision = False
    if min_dist_to_obs != float('inf'):
        is_collision = (min_dist_to_obs < COLLISION_THRESHOLD)
    is_success = (not is_collision) and (max_reward > 0.85)

    metrics = {
        "collision": is_collision,
        "reward": float(max_reward),
        "success": bool(is_success),
        "min_dist": float(min_dist_to_obs) if min_dist_to_obs != float('inf') else float('inf'),
        "collision_threshold": float(COLLISION_THRESHOLD),
    }

    return imgs, metrics


if __name__ == "__main__":
    output_dir = PROJECT_ROOT / "outputs" / "fp-mode1-guidance=0.7"
    os.makedirs(output_dir, exist_ok=True)

    base_seed = 500
    num_trials = 50
    mode_to_test = 1

    print(f"Starting Batch Experiment: Mode {mode_to_test}, Trials {num_trials}")

    success_count = 0
    collision_count = 0
    reward_list = []

    for i in range(num_trials):
        current_seed = base_seed + i

        print(f"--- Trial {i+1}/{num_trials} (Seed: {current_seed}) ---")

        imgs, metrics = run_guided_inference_visualized(
            obstacle_mode=mode_to_test,
            start_obs_pos_norm=[0.5, 0.5],
            max_guidance_scale=0.7,
            seed=current_seed,
        )

        print(f"Reward(max): {metrics['reward']:.3f} | Collision: {metrics['collision']} | "
              f"Success(no collision & reward>0.85): {metrics['success']} | "
              f"MinDist: {metrics['min_dist']:.2f} (thr={metrics['collision_threshold']:.2f})")

        reward_list.append(metrics["reward"])
        if metrics["collision"]:
            collision_count += 1
        if metrics["success"]:
            success_count += 1

        if i < 50:
            save_name = f"trial_{i}_seed_{current_seed}_mode_{mode_to_test}.gif"
            save_path = os.path.join(output_dir, save_name)
            if len(imgs) > 0:
                imageio.mimsave(save_path, imgs, fps=20, loop=0)
                print(f"Saved GIF: {save_path}")

    print(f"\n========================================")
    print(f"Guided Collision Rate: {collision_count}/{num_trials} ({(collision_count/num_trials)*100:.1f}%)")
    print(f"Guided Success Rate (no collision & reward>0.85): {success_count}/{num_trials} ({(success_count/num_trials)*100:.1f}%)")
    avg_reward = (sum(reward_list) / len(reward_list)) if len(reward_list) > 0 else 0.0
    print(f"Guided Avg Reward(max): {avg_reward:.3f}")
    print(f"========================================")
