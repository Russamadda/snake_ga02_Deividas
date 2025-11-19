import json
import time
import random
import os

import numpy as np
import pandas as pd
from tqdm import tqdm
import torch

from utils import play_game2
from game_environment import SnakeNumpy
from agent import DeepQLearningAgent

# Version and training settings
# version = "v17.1", episodes = 200000, train_batch_size = 64
# version = "v17.1_batch128", episodes = 20000, train_batch_size = 128
# version = "v17.1_pretrain", episodes = 20000, train_batch_size = 64

version = "v17.1"
episodes = 200000
train_batch_size = 64

# Fixes random seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# Load the config for this version
with open(f"model_config/{version}.json", "r") as f:
    cfg = json.load(f)

board_size = cfg["board_size"]
frames = cfg["frames"]
max_time_limit = cfg["max_time_limit"]
supervised = bool(cfg["supervised"])
n_actions = cfg["n_actions"]
obstacles = bool(cfg["obstacles"])
buffer_size = cfg["buffer_size"]

# Training parameters
log_frequency = 500
games_eval = 8

# Create agent
agent = DeepQLearningAgent(
    board_size=board_size,
    frames=frames,
    n_actions=n_actions,
    buffer_size=buffer_size,
    version=version,
)
print("Agent is DeepQLearningAgent")

# Epsilon-greedy parameters
epsilon = 1.0
epsilon_end = 0.01
decay = 0.97
reward_type = "current"
sample_actions = False
n_games_training = 8 * 16

# Warm-up buffer
if supervised:
    # original supervised pretraining used TensorFlow
    raise NotImplementedError("Supervised mode is not used in this PyTorch version.")
else:
    games = 512
    env_warm = SnakeNumpy(
        board_size=board_size,
        frames=frames,
        max_time_limit=max_time_limit,
        games=games,
        frame_mode=True,
        obstacles=obstacles,
        version=version,
    )

    t0 = time.time()
    _ = play_game2(
        env_warm,
        agent,
        n_actions,
        n_games=games,
        record=True,
        epsilon=epsilon,
        verbose=True,
        reset_seed=False,
        frame_mode=True,
        total_frames=games * 64,
    )
    print(f"Playing {games * 64} frames took {time.time() - t0:.2f}s")

# Training and evaluation environments
env = SnakeNumpy(
    board_size=board_size,
    frames=frames,
    max_time_limit=max_time_limit,
    games=n_games_training,
    frame_mode=True,
    obstacles=obstacles,
    version=version,
)

env_eval = SnakeNumpy(
    board_size=board_size,
    frames=frames,
    max_time_limit=max_time_limit,
    games=games_eval,
    frame_mode=True,
    obstacles=obstacles,
    version=version,
)

# Logging dictionary
model_logs = {
    "iteration": [],
    "reward_mean": [],
    "length_mean": [],
    "games": [],
    "loss": [],
}

# Main training loop
for index in tqdm(range(episodes)):
    # collect experience into replay buffer
    _, _, _ = play_game2(
        env,
        agent,
        n_actions,
        epsilon=epsilon,
        n_games=n_games_training,
        record=True,
        sample_actions=sample_actions,
        reward_type=reward_type,
        frame_mode=True,
        total_frames=n_games_training,
        stateful=True,
    )

    # train DQN if we have enough samples in buffer
    if agent.get_buffer_size() >= train_batch_size:
        loss = agent.train_agent(
            batch_size=train_batch_size,
            num_games=n_games_training,
            reward_clip=True,
        )
    else:
        loss = 0.0

    # evaluate every log_frequency iterations
    if (index + 1) % log_frequency == 0:
        rewards, lengths, eval_games = play_game2(
            env_eval,
            agent,
            n_actions,
            n_games=games_eval,
            epsilon=-1,          # greedy evaluation
            record=False,
            sample_actions=False,
            frame_mode=True,
            total_frames=-1,
            total_games=games_eval,
        )

        model_logs["iteration"].append(index + 1)
        model_logs["reward_mean"].append(round(int(rewards) / eval_games, 2))
        model_logs["length_mean"].append(round(int(lengths) / eval_games, 2))
        model_logs["games"].append(eval_games)
        model_logs["loss"].append(loss)

        os.makedirs("model_logs", exist_ok=True)
        pd.DataFrame(model_logs)[
            ["iteration", "reward_mean", "length_mean", "games", "loss"]
        ].to_csv(f"model_logs/{version}.csv", index=False)

        # update target net and save model
        os.makedirs(f"models/{version}", exist_ok=True)
        agent.update_target_net()
        agent.save_model(file_path=f"models/{version}", iteration=(index + 1))

        # decay epsilon
        epsilon = max(epsilon * decay, epsilon_end)
