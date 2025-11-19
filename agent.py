from replay_buffer import ReplayBuffer, ReplayBufferNumpy
import numpy as np
import time
import pickle
from collections import deque
import json
import torch
import torch.nn as nn
import torch.optim as optim


class Agent:
    # Base class for all agents 
    def __init__(
        self,
        board_size=10,
        frames=2,
        buffer_size=10000,
        gamma=0.99,
        n_actions=3,
        use_target_net=True,
        version="",
    ):
        # Basic configuration for the agent
        self._board_size = board_size
        self._n_frames = frames
        self._buffer_size = buffer_size
        self._n_actions = n_actions
        self._gamma = gamma
        self._use_target_net = use_target_net

        # State shape from the environment 
        self._input_shape = (self._board_size, self._board_size, self._n_frames)

        # Replay buffer
        self.reset_buffer()

        # Grid of indices used for (row, col)
        self._board_grid = np.arange(0, self._board_size**2).reshape(
            self._board_size, -1
        )

        self._version = version

    def get_gamma(self):
        # Return discount factor gamma
        return self._gamma

    def reset_buffer(self, buffer_size=None):
        # Reset or recreate the replay bufferr
        if buffer_size is not None:
            self._buffer_size = buffer_size

        self._buffer = ReplayBufferNumpy(
            self._buffer_size, self._board_size, self._n_frames, self._n_actions
        )

    def get_buffer_size(self):
        # Return current number of transitions stored in the buffer
        return self._buffer.get_current_size()

    def add_to_buffer(self, board, action, reward, next_board, done, legal_moves):
        # Store a transition in the replay buffer
        self._buffer.add_to_buffer(
            board, action, reward, next_board, done, legal_moves
        )

    def save_buffer(self, file_path="", iteration=None):
        # Save replay buffer to disk
        if iteration is not None:
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0

        with open(f"{file_path}/buffer_{iteration:04d}", "wb") as f:
            pickle.dump(self._buffer, f)

    def load_buffer(self, file_path="", iteration=None):
        # Load replay buffer from disk
        if iteration is not None:
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0

        with open(f"{file_path}/buffer_{iteration:04d}", "rb") as f:
            self._buffer = pickle.load(f)

    def _point_to_row_col(self, point):
        # Convert flattened index to (row, col)
        return (point // self._board_size, point % self._board_size)

    def _row_col_to_point(self, row, col):
        # Convert (row, col) to flattened index
        return row * self._board_size + col


class DQNNet(nn.Module):
    # CNN used as Q-network for the DQN agent
    def __init__(self, board_size, n_frames, n_actions):
        super().__init__()

        # Convolutional feature extractor
        self.conv = nn.Sequential(
            nn.Conv2d(n_frames, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=6),
            nn.ReLU(),
        )

        # After the last conv, spatial size is (board_size - 5)
        conv_out = (board_size - 5) * (board_size - 5) * 64

        # Fully connected layers mapping to Q-values
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


class DeepQLearningAgent(Agent):
    # DQN agent implemented in PyTorch
    def __init__(
        self,
        board_size=10,
        frames=4,
        buffer_size=10000,
        gamma=0.99,
        n_actions=3,
        use_target_net=True,
        version="",
    ):
        super().__init__(
            board_size=board_size,
            frames=frames,
            buffer_size=buffer_size,
            gamma=gamma,
            n_actions=n_actions,
            use_target_net=use_target_net,
            version=version,
        )

        # Use GPU if availlable
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Online Q-network
        self._model = DQNNet(board_size, frames, n_actions).to(self.device)

        # Optional target network
        if use_target_net:
            self._target_net = DQNNet(board_size, frames, n_actions).to(self.device)
            self.update_target_net()
        else:
            self._target_net = None

        # Optimizer
        self.optimizer = optim.RMSprop(self._model.parameters(), lr=0.0005)

    def _prepare_input(self, board):
        # Convert numpy board (H, W, C) or (N, H, W, C) to PyTorch tensor (N, C, H, W)
        if board.ndim == 3:
            board = board.reshape((1,) + board.shape)

        # Values are normalised to [0, 1] by dividing by 4
        board = board.astype(np.float32) / 4.0
        board = np.transpose(board, (0, 3, 1, 2))  # (N, C, H, W)
        return torch.tensor(board, dtype=torch.float32, device=self.device)

    def _get_model_outputs(self, board, model=None):
        # Run forward pass through the network and return Q-values as numpy array
        if model is None:
            model = self._model

        x = self._prepare_input(board)
        with torch.no_grad():
            q = model(x)
        return q.cpu().numpy()

    def move(self, board, legal_moves, value=None):
        # Choose greedy action while masking out illegal moves
        qvals = self._get_model_outputs(board)

        # Set Q-values of illegal actions to -inf so they are never chosen
        masked = np.where(legal_moves == 1, qvals, -np.inf)
        return np.argmax(masked, axis=1)

    def train_agent(self, batch_size=32, num_games=1, reward_clip=False):
        # Perform one gradient update using a batch from the replay buffer
        s, a, r, next_s, done, legal_moves = self._buffer.sample(batch_size)

        # Optional reward clipping to {-1, 0, 1}
        if reward_clip:
            r = np.sign(r)

        state = self._prepare_input(s)
        next_state = self._prepare_input(next_s)

        # Actions are stored as one-hot vectors; convert to indices
        action = torch.tensor(
            a.argmax(axis=1), dtype=torch.long, device=self.device
        )
        reward = torch.tensor(r, dtype=torch.float32, device=self.device).view(-1)
        done = torch.tensor(done, dtype=torch.float32, device=self.device).view(-1)
        legal_moves_t = torch.tensor(
            legal_moves, dtype=torch.float32, device=self.device
        )

        # Q(s, a) for the actions taken
        q_pred = self._model(state)
        q_pred_selected = q_pred.gather(1, action.view(-1, 1)).squeeze()

        # Q(next_s, a') from target or online network
        if self._target_net is not None:
            next_q = self._target_net(next_state)
        else:
            next_q = self._model(next_state)

        # Mask out illegal actions in next state
        next_q = next_q * legal_moves_t + (-1e9) * (1 - legal_moves_t)
        max_next_q = next_q.max(1)[0].detach()

        # TD target: r + gamma * max_a' Q(next_s, a') for non-terminal transitions
        target = reward + (1 - done) * self._gamma * max_next_q

        # Huber loss between predicted Q(s, a) and target
        loss = nn.SmoothL1Loss()(q_pred_selected, target)

        # Gradient step
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return float(loss.item())

    def update_target_net(self):
        # Copy parameters from online network to target network
        if self._target_net is not None:
            self._target_net.load_state_dict(self._model.state_dict())

    def save_model(self, file_path="", iteration=0):
        # Save online (and target) network parameters to disk
        torch.save(self._model.state_dict(), f"{file_path}/model_{iteration:04d}.pth")
        if self._target_net is not None:
            torch.save(
                self._target_net.state_dict(),
                f"{file_path}/model_{iteration:04d}_target.pth",
            )

    def load_model(self, file_path="", iteration=0):
        # Load online (and target) network parameters from disk
        self._model.load_state_dict(
            torch.load(f"{file_path}/model_{iteration:04d}.pth")
        )
        if self._target_net is not None:
            self._target_net.load_state_dict(
                torch.load(f"{file_path}/model_{iteration:04d}_target.pth")
            )


class HamiltonianCycleAgent(Agent):
    # Agent that follows a precomputed Hamiltonian cycle on the board
    def __init__(
        self,
        board_size=10,
        frames=4,
        buffer_size=10000,
        gamma=0.99,
        n_actions=3,
        use_target_net=False,
        version="",
    ):
        assert board_size % 2 == 0, "Board size should be odd for hamiltonian cycle"
        Agent.__init__(
            self,
            board_size=board_size,
            frames=frames,
            buffer_size=buffer_size,
            gamma=gamma,
            n_actions=n_actions,
            use_target_net=use_target_net,
            version=version,
        )
        # Precompute the cycle
        self._get_cycle_square()

    def _get_neighbors(self, point):
        # Get valid neighbors inside the inner (board_size - 2) x (board_size - 2) area
        row, col = point // self._board_size, point % self._board_size
        neighbors = []
        for delta_row, delta_col in [[-1, 0], [1, 0], [0, 1], [0, -1]]:
            new_row, new_col = row + delta_row, col + delta_col
            if (
                1 <= new_row <= self._board_size - 2
                and 1 <= new_col <= self._board_size - 2
            ):
                neighbors.append(new_row * self._board_size + new_col)
        return neighbors

    def _hamil_util(self):
        # Backtracking helper for computing a Hamiltonian cycle (unused when using _get_cycle_square)
        neighbors = self._get_neighbors(self._cycle[self._index])
        if self._index == (self._board_size - 2) ** 2 - 1:
            if self._start_point in neighbors:
                return True
            else:
                return False
        else:
            for i in neighbors:
                if i not in self._cycle_set:
                    self._index += 1
                    self._cycle[self._index] = i
                    self._cycle_set.add(i)
                    ret = self._hamil_util()
                    if ret:
                        return True
                    else:
                        self._cycle_set.remove(self._cycle[self._index])
                        self._index -= 1
            return False

    def _get_cycle(self):
        # Backtracking based Hamiltonian cycle (not used in the final setup)
        self._start_point = 1 * self._board_size + 1
        self._cycle = np.zeros(((self._board_size - 2) ** 2,))
        self._index = 0
        self._cycle[self._index] = self._start_point
        self._cycle_set = set([self._start_point])
        _ = self._hamil_util()

    def _get_cycle_square(self):
        # Simple Hamiltonian cycle for a square board using a "snake" pattern
        self._cycle = np.zeros(((self._board_size - 2) ** 2,), dtype=np.int64)
        index = 0
        sp = 1 * self._board_size + 1
        while index < self._cycle.shape[0]:
            if index == 0:
                pass
            elif (
                (sp // self._board_size) == 2
                and (sp % self._board_size) == self._board_size - 2
            ):
                sp = ((sp // self._board_size) - 1) * self._board_size + (
                    sp % self._board_size
                )
            elif index != 1 and sp // self._board_size == 1:
                sp = (sp // self._board_size) * self._board_size + (
                    (sp % self._board_size) - 1
                )
            elif (sp % self._board_size) % 2 == 1:
                sp = ((sp // self._board_size) + 1) * self._board_size + (
                    sp % self._board_size
                )
                if sp // self._board_size == self._board_size - 1:
                    sp = ((sp // self._board_size) - 1) * self._board_size + (
                        (sp % self._board_size) + 1
                    )
            else:
                sp = ((sp // self._board_size) - 1) * self._board_size + (
                    sp % self._board_size
                )
                if sp // self._board_size == 1:
                    sp = ((sp // self._board_size) + 1) * self._board_size + (
                        (sp % self._board_size) + 1
                    )
            self._cycle[index] = sp
            index += 1

    def move(self, board, legal_moves, values):
        # Follow the Hamiltonian cycle to choose the next action
        cy_len = (self._board_size - 2) ** 2
        curr_head = np.sum(
            self._board_grid
            * (board[:, :, 0] == values["head"]).reshape(
                self._board_size, self._board_size
            )
        )
        index = 0
        while True:
            if self._cycle[index] == curr_head:
                break
            index = (index + 1) % cy_len
        prev_head = self._cycle[(index - 1) % cy_len]
        next_head = self._cycle[(index + 1) % cy_len]

        if board[prev_head // self._board_size, prev_head % self._board_size, 0] == 0:
            if next_head > curr_head:
                return 3
            else:
                return 1
        else:
            curr_head_row, curr_head_col = self._point_to_row_col(curr_head)
            prev_head_row, prev_head_col = self._point_to_row_col(prev_head)
            next_head_row, next_head_col = self._point_to_row_col(next_head)
            dx = next_head_col - curr_head_col
            dy = -next_head_row + curr_head_row
            if dx == 1 and dy == 0:
                return 0
            elif dx == 0 and dy == 1:
                return 1
            elif dx == -1 and dy == 0:
                return 2
            elif dx == 0 and dy == -1:
                return 3
            else:
                return -1

    def get_action_proba(self, board, values):
        # Compatibility method: return a one-hot action distribution
        move = self.move(board, values)
        prob = [0] * self._n_actions
        prob[move] = 1
        return prob

    def _get_model_outputs(self, board=None, model=None):
        # Compatibility method (not used for this agent)
        return [[0] * self._n_actions]

    def load_model(self, **kwargs):
        # Compatibility method (no model to load)
        pass


class BreadthFirstSearchAgent(Agent):
    # Agent that finds a shortest path to food using BFS on the board
    def _get_neighbors(self, point, values, board):
        # Get neighbors that are either empty, food, or head
        row, col = self._point_to_row_col(point)
        neighbors = []
        for delta_row, delta_col in [[-1, 0], [1, 0], [0, 1], [0, -1]]:
            new_row, new_col = row + delta_row, col + delta_col
            if board[new_row][new_col] in [
                values["board"],
                values["food"],
                values["head"],
            ]:
                neighbors.append(new_row * self._board_size + new_col)
        return neighbors

    def _get_shortest_path(self, board, values):
        # Compute shortest path from head to food using BFS
        board = board[:, :, 0]
        head = (self._board_grid * (board == values["head"])).sum()
        points_to_search = deque()
        points_to_search.append(head)
        path = []
        row, col = self._point_to_row_col(head)
        distances = np.ones((self._board_size, self._board_size)) * np.inf
        distances[row][col] = 0
        visited = np.zeros((self._board_size, self._board_size))
        visited[row][col] = 1
        found = False

        while not found:
            if len(points_to_search) == 0:
                # No path found; return empty path
                path = []
                break
            else:
                curr_point = points_to_search.popleft()
                curr_row, curr_col = self._point_to_row_col(curr_point)
                n = self._get_neighbors(curr_point, values, board)
                if len(n) == 0:
                    continue
                for p in n:
                    row, col = self._point_to_row_col(p)
                    if distances[row][col] > 1 + distances[curr_row][curr_col]:
                        distances[row][col] = 1 + distances[curr_row][curr_col]
                    if board[row][col] == values["food"]:
                        found = True
                        break
                    if visited[row][col] == 0:
                        visited[curr_row][curr_col] = 1
                        points_to_search.append(p)

        # Reconstruct path from food back to head
        curr_point = (self._board_grid * (board == values["food"])).sum()
        path.append(curr_point)
        while True:
            curr_row, curr_col = self._point_to_row_col(curr_point)
            if distances[curr_row][curr_col] == np.inf:
                # No path possible
                return []
            if distances[curr_row][curr_col] == 0:
                # Reached head
                break
            n = self._get_neighbors(curr_point, values, board)
            for p in n:
                row, col = self._point_to_row_col(p)
                if (
                    distances[row][col] != np.inf
                    and distances[row][col]
                    == distances[curr_row][curr_col] - 1
                ):
                    path.append(p)
                    curr_point = p
                    break
        return path

    def move(self, board, legal_moves, values):
        # Follow BFS path to food to decide action
        if board.ndim == 3:
            board = board.reshape((1,) + board.shape)
        board_main = board.copy()
        a = np.zeros((board.shape[0],), dtype=np.uint8)

        for i in range(board.shape[0]):
            board = board_main[i, :, :, :]
            path = self._get_shortest_path(board, values)
            if len(path) == 0:
                a[i] = 1
                continue

            next_head = path[-2]
            curr_head = (
                self._board_grid * (board[:, :, 0] == values["head"])
            ).sum()

            # Determine previous head position
            if (
                (board[:, :, 0] == values["head"])
                + (board[:, :, 0] == values["snake"])
                == (board[:, :, 1] == values["head"])
                + (board[:, :, 1] == values["snake"])
            ).all():
                prev_head = curr_head - 1
            else:
                prev_head = (
                    self._board_grid * (board[:, :, 1] == values["head"])
                ).sum()

            curr_head_row, curr_head_col = self._point_to_row_col(curr_head)
            prev_head_row, prev_head_col = self._point_to_row_col(prev_head)
            next_head_row, next_head_col = self._point_to_row_col(next_head)

            dx = next_head_col - curr_head_col
            dy = -next_head_row + curr_head_row

            if dx == 1 and dy == 0:
                a[i] = 0
            elif dx == 0 and dy == 1:
                a[i] = 1
            elif dx == -1 and dy == 0:
                a[i] = 2
            elif dx == 0 and dy == -1:
                a[i] = 3
            else:
                a[i] = 0

        return a

    def get_action_proba(self, board, values):
        # Compatibility method: return one-hot action distribution
        move = self.move(board, values)
        prob = [0] * self._n_actions
        prob[move] = 1
        return prob

    def _get_model_outputs(self, board=None, model=None):
        # Compatibility method (no network here)
        return [[0] * self._n_actions]

    def load_model(self, **kwargs):
        # Compatibility method (nothing to load)
        pass
