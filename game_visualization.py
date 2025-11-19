# Visualize how a trained agent plays Snake and save video files.

import json
import os
import numpy as np
import torch

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from agent import DeepQLearningAgent, HamiltonianCycleAgent, BreadthFirstSearchAgent
from game_environment import Snake
from utils import visualize_game


def main():
    version = "v17.1_pretrain" # Model version (changable: v17.1, v17.1_batch128, v17.1_pretrain)

    # Which checkpoints to visualize
    iteration_list = [20000] # Iterations to visualize     
    max_time_limit_override = 398  

    # Reproducibility
    np.random.seed(42)
    torch.manual_seed(42)

    # Load config
    with open(f"model_config/{version}.json", "r") as f:
        m = json.load(f)

    board_size = m["board_size"]
    frames = m["frames"]
    max_time_limit = max_time_limit_override or m["max_time_limit"]
    obstacles = bool(m["obstacles"])

    # Environment for visualization (non-vectorized Snake)
    env = Snake(
        board_size=board_size,
        frames=frames,
        max_time_limit=max_time_limit,
        obstacles=obstacles,
        version=version,
    )
    env.reset()
    n_actions = env.get_num_actions()

    # Choose which agent to visualize
    agent = DeepQLearningAgent(
        board_size=board_size,
        frames=frames,
        n_actions=n_actions,
        buffer_size=10,
        version=version,
    )
    # You *could* instead visualize HamiltonianCycleAgent or BreadthFirstSearchAgent
    # by creating those here and skipping load_model.

    for iteration in iteration_list:
        agent.load_model(file_path=f"models/{version}", iteration=iteration)

        for i in range(5):
            out_path = f"images/game_visual_{version}_{iteration}_run_{i}.mp4"
            visualize_game(
                env,
                agent,
                path=out_path,
                debug=False,
                animate=True,
                fps=12,
            )
            print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
