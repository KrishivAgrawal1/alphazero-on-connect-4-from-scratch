"""
AlphaZero on Connect-4 from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_empty_board
import numpy as np

def make_empty_board():
    """Return a 6x7 integer numpy array of zeros representing an empty Connect-4 board."""
    # TODO: create a 6x7 integer array of zeros and return it
    
    return np.zeros((6, 7), dtype=int)

# Step 2 - column_top_row
def column_top_row(board, column):
    """Return the lowest empty row in `column`, or -1 if the column is full."""
    # TODO: scan the column from the bottom up and return the first empty row index
    
    col = board[:, column]
    reversed_col = col[::-1]

    if np.any(reversed_col == 0):
        # Index from the bottom (0 = bottom row)
        bottom_offset = np.argmax(reversed_col == 0)
        # Convert back to standard top-down row index
        return len(col) - 1 - bottom_offset
    
    return -1

# Step 3 - drop_piece
def drop_piece(board, column, player):
    # TODO: place `player` in the lowest empty row of `column` and return the new board
    x = column_top_row(board, column)
    if x == -1:
        raise ValueError
    else:
        y = board.copy()
        y[x, column] = player
        return y

# Step 4 - column_full
import numpy as np

def column_full(board, column):
    """Return True if `column` has no empty rows left."""
    # TODO: check whether the column can still accept a piece
    return (-1 == column_top_row(board, column))

# Step 5 - valid_moves
def valid_moves(board):
    # TODO: return a list of column indices that still have at least one empty row
    ans = []
    for i in range(7):
        if (column_full(board, i) == False):
            ans.append(i)
    return ans

# Step 6 - four_in_a_row_horizontal
def four_in_a_row_horizontal(board):
    # TODO: scan every row for four consecutive matching non-zero pieces horizontally
    for row in board:
        for i in range(4):
            a = row[i:i+4]
            if np.count_nonzero(a == 1) == 4: 
                return 1
            if np.count_nonzero(a == 2) == 4:
                return 2
    return 0

# Step 7 - four_in_a_row_vertical
def four_in_a_row_vertical(board):
    # TODO: scan every column for four consecutive matching non-zero pieces vertically
    
    for i in range(3):
        a = board[i:i+4, :]
        c = np.count_nonzero(a == 1, axis = 0)
        if np.any(c == 4):
            return 1
        d = np.count_nonzero(a == 2, axis = 0)
        if np.any(d == 4):
            return 2
    return 0

# Step 8 - four_in_a_row_diagonal_down_right
def four_in_a_row_diagonal_down_right(board):
    rows, cols = board.shape  # (6, 7)

    for r in range(rows - 3):      # rows 0, 1, 2
        for c in range(cols - 3):  # cols 0, 1, 2, 3
            player = board[r, c]
            if player != 0 and (
                player == board[r + 1, c + 1] == board[r + 2, c + 2] == board[r + 3, c + 3]
            ):
                return int(player)

    return 0

# Step 9 - four_in_a_row_diagonal_up_right
def four_in_a_row_diagonal_up_right(board):
    rows, cols = board.shape  # (6, 7)

    for r in range(3, rows):       # rows 3, 4, 5
        for c in range(cols - 3):  # cols 0, 1, 2, 3
            player = board[r, c]
            if player != 0 and (
                player == board[r - 1, c + 1] == board[r - 2, c + 2] == board[r - 3, c + 3]
            ):
                return int(player)

    return 0

# Step 10 - check_winner
import numpy as np

def check_winner(board):
    """Return 1 or 2 if that player has four in a row, else 0."""
    # TODO: combine the four direction scans and return the first non-zero result
    a = four_in_a_row_diagonal_down_right(board)
    b = four_in_a_row_diagonal_up_right(board)
    c = four_in_a_row_horizontal(board)
    d = four_in_a_row_vertical(board)

    return max(a, b, c, d)

# Step 11 - board_is_full
def board_is_full(board):
    # TODO: return True when no column has an empty slot left
    return bool(np.all(board[0] != 0))

# Step 12 - is_terminal
def is_terminal(board):
    # TODO: return (done, winner) using check_winner and board_is_full.
    a = board_is_full(board)
    b = check_winner(board)
    if b != 0:
        a = True
    return (a, b)

# Step 13 - other_player
def other_player(player):
    # TODO: return the opponent's player code (1 <-> 2)
    if player == 1:
        return 2
    return 1

# Step 14 - step_env
def step_env(board, column, player):
    # TODO: drop piece for player, then return (new_board, done, winner, next_player).
    n = drop_piece(board, column, player)
    a, w = is_terminal(n)
    return (n, a, w, other_player(player))

# Step 15 - encode_board
def encode_board(board, current_player):
    """Encode a 6x7 board as a (2, 6, 7) float32 tensor from current_player's view."""
    # TODO: build two binary planes (current player, opponent) and stack them
    a = (board == current_player)
    b = (board == other_player(current_player))
    c = np.where(a, 1.0, 0.0)
    d = np.where(b, 1.0, 0.0)
    ans = np.array([c, d], dtype=np.float32)
    return ans

# Step 16 - board_to_torch_tensor
def board_to_torch_tensor(board, current_player):
    # TODO: encode the board and return it as a float32 torch tensor of shape (1, 2, 6, 7).
    a = encode_board(board, current_player)
    b = torch.tensor(a, dtype=torch.float32)
    return b.unsqueeze(0)

# Step 17 - init_conv_backbone
def init_conv_backbone(in_channels=2, hidden_channels=16):
    # TODO: Build a small convolutional backbone preserving the 6x7 spatial shape.
    a = torch.nn.Sequential(
        torch.nn.Conv2d(in_channels, hidden_channels, kernel_size = 3, stride = 1, padding = 1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(hidden_channels, hidden_channels, kernel_size = 3, stride = 1, padding = 1),
        torch.nn.ReLU()
    )
    return a

# Step 18 - init_policy_head
import torch
import torch.nn as nn

def init_policy_head(hidden_channels=16, num_columns=7):
    """Return an nn.Module mapping (B, hidden_channels, 6, 7) -> (B, num_columns) logits."""
    # TODO: build a small policy head that projects backbone features to column logits
    return torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(42 * hidden_channels, num_columns)
    )

# Step 19 - init_value_head
import torch
import torch.nn as nn

def init_value_head(hidden_channels=16):
    """Return an nn.Module mapping (B, hidden_channels, 6, 7) -> (B, 1) in (-1, 1)."""
    # TODO: build a value head that collapses backbone features to a single bounded scalar per board.
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(hidden_channels*42, 1),
        nn.Tanh()
    )

# Step 20 - build_policy_value_net
import torch
import torch.nn as nn

def build_policy_value_net(in_channels=2, hidden_channels=16, num_columns=7):
    """Compose backbone + policy head + value head into one nn.Module."""
    # TODO: build an nn.Module with backbone, policy_head, value_head attributes
    class PolicyValueNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = init_conv_backbone(in_channels, hidden_channels)
            self.policy_head = init_policy_head(hidden_channels, num_columns)
            self.value_head = init_value_head(hidden_channels)

        def forward(self, x):
            rep = self.backbone(x)
            a = self.policy_head(rep)
            v = self.value_head(rep)
            return (a, v)
    return PolicyValueNet()

# Step 21 - policy_value_forward
import torch
import torch.nn as nn

def policy_value_forward(net, encoded_board):
    """Run encoded_board (B,2,6,7) through net and return (logits, value)."""
    # TODO: call the network on the encoded board and return its two outputs
    return net(encoded_board)

# Step 22 - action_mask
import numpy as np

def action_mask(board):
    # TODO: return a length-7 boolean mask, True where the column is legal
    v = valid_moves(board)
    a = np.array([False] * 7)
    a[v] = 1
    return a

# Step 23 - masked_policy_logits
import torch

def masked_policy_logits(logits, mask):
    """Set logits at illegal columns to -inf.

    logits: torch.Tensor of shape (..., 7)
    mask:   bool array/tensor of shape (7,), True = legal
    returns: torch.Tensor of same shape as logits
    """
    # TODO: replace logits at illegal columns with negative infinity
    a = torch.as_tensor(mask, dtype=torch.bool, device = logits.device)
    return torch.where(a, logits, float("-inf"))

# Step 24 - masked_log_softmax (not yet solved)
# TODO: implement

# Step 25 - sample_action_from_policy (not yet solved)
# TODO: implement

# Step 26 - greedy_action_from_policy (not yet solved)
# TODO: implement

# Step 27 - make_mcts_node (not yet solved)
# TODO: implement

# Step 28 - node_q_value (not yet solved)
# TODO: implement

# Step 29 - ucb_score (not yet solved)
# TODO: implement

# Step 30 - select_best_child (not yet solved)
# TODO: implement

# Step 31 - select_leaf (not yet solved)
# TODO: implement

# Step 32 - evaluate_with_network (not yet solved)
# TODO: implement

# Step 33 - expand_node (not yet solved)
# TODO: implement

# Step 34 - backup_value (not yet solved)
# TODO: implement

# Step 35 - run_one_simulation (not yet solved)
# TODO: implement

# Step 36 - run_mcts (not yet solved)
# TODO: implement

# Step 37 - visit_count_policy (not yet solved)
# TODO: implement

# Step 38 - mcts_choose_action (not yet solved)
# TODO: implement

# Step 39 - record_self_play_step (not yet solved)
# TODO: implement

# Step 40 - play_self_play_game (not yet solved)
# TODO: implement

# Step 41 - assign_value_targets (not yet solved)
# TODO: implement

# Step 42 - generate_self_play_batch (not yet solved)
# TODO: implement

# Step 43 - value_loss_mse (not yet solved)
# TODO: implement

# Step 44 - policy_loss_cross_entropy (not yet solved)
# TODO: implement

# Step 45 - l2_regularization_loss (not yet solved)
# TODO: implement

# Step 46 - combined_loss (not yet solved)
# TODO: implement

# Step 47 - encode_batch_states (not yet solved)
# TODO: implement

# Step 48 - iterate_minibatches (not yet solved)
# TODO: implement

# Step 49 - training_step (not yet solved)
# TODO: implement

# Step 50 - training_epoch (not yet solved)
# TODO: implement

# Step 51 - self_play_iteration (not yet solved)
# TODO: implement

# Step 52 - train_loop (not yet solved)
# TODO: implement

# Step 53 - random_policy_action (not yet solved)
# TODO: implement

# Step 54 - greedy_agent_action (not yet solved)
# TODO: implement

# Step 55 - play_one_match (not yet solved)
# TODO: implement

# Step 56 - match_win_rate (not yet solved)
# TODO: implement

# Step 57 - evaluate_against_random (not yet solved)
# TODO: implement

