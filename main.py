import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class TicTacToeEnv:
    def __init__(self, size=3):
        self.size = size
        self.n_cells = size * size
        self.board = np.zeros(self.n_cells, dtype=np.int8)

    def reset(self):
        self.board[:] = 0
        return self.board.copy()

    def available_actions(self):
        return np.where(self.board == 0)[0]

    def check_winner(self):
        b = self.board.reshape(self.size, self.size)

        for i in range(self.size):
            row = b[i, :]
            col = b[:, i]
            if np.all(row == 1) or np.all(col == 1):
                return 1
            if np.all(row == -1) or np.all(col == -1):
                return -1

        diag1 = np.diag(b)
        diag2 = np.diag(np.fliplr(b))
        if np.all(diag1 == 1) or np.all(diag2 == 1):
            return 1
        if np.all(diag1 == -1) or np.all(diag2 == -1):
            return -1

        if not (b == 0).any():
            return 0  # draw

        return None  

    def play(self, action, player):
        if self.board[action] != 0:
            raise ValueError("Invalid move")
        self.board[action] = player
        winner = self.check_winner()
        done = winner is not None
        return self.board.copy(), done, winner

class DQN(nn.Module):
    def __init__(self, board_size):
        super().__init__()
        self.size = board_size
        self.n_cells = board_size * board_size
        self.net = nn.Sequential(
            nn.Linear(self.n_cells, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.n_cells)
        )

    def forward(self, x):
        return self.net(x)

def select_action(model, state, valid_actions, epsilon=0.1):
    if len(valid_actions) == 0:
        return None
    if random.random() < epsilon:
        return int(random.choice(valid_actions))
    state_v = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        q_vals = model(state_v)[0].numpy()

    mask = np.full_like(q_vals, -1e9, dtype=np.float32)
    mask[valid_actions] = q_vals[valid_actions]
    return int(mask.argmax())

def train_step(model, optimizer, state, action, reward, next_state, done, valid_next_actions, gamma=0.99):
    model.train()
    state_v = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    q_vals = model(state_v)[0]

    with torch.no_grad():
        if done:
            target_val = torch.tensor(reward, dtype=torch.float32)
        else:
            next_state_v = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0)
            next_q_vals = model(next_state_v)[0]
            mask = torch.full_like(next_q_vals, -1e9)
            mask[valid_next_actions] = next_q_vals[valid_next_actions]
            target_val = reward + gamma * torch.max(mask)

    target_q = q_vals.clone().detach()
    target_q[action] = target_val

    loss = F.mse_loss(q_vals, target_q)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())

def render_board(board, size):
    b = board.reshape(size, size)
    print()
    for i in range(size):
        row_str = []
        for j in range(size):
            v = b[i, j]
            if v == 1:
                row_str.append("X")
            elif v == -1:
                row_str.append("O")
            else:
                row_str.append(".")
        print(" ".join(row_str))
    print()

def train_tictactoe(board_size=3, episodes=3000, epsilon_start=1.0, epsilon_end=0.05):
    env = TicTacToeEnv(board_size)
    model = DQN(board_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epsilon = epsilon_start
    epsilon_decay = (epsilon_start - epsilon_end) / max(1, episodes)

    for ep in range(episodes):
        state = env.reset()
        done = False
        player_turn = 1  

        while not done:
            if player_turn == 1:
                valid_actions = env.available_actions()
                action = select_action(model, state, valid_actions, epsilon)

                next_state, done, winner = env.play(action, player_turn)

                if done:
                    if winner == 1:
                        reward = 1.0
                    elif winner == -1:
                        reward = -1.0
                    else:
                        reward = 0.0
                    train_step(model, optimizer, state, action, reward, next_state, True, [])
                else:
                    next_valid_actions = env.available_actions()
                    reward = 0.0
                    train_step(model, optimizer, state, action, reward, next_state, False, next_valid_actions)

                state = next_state
                player_turn = -1

            else:
                valid_actions = env.available_actions()
                if len(valid_actions) == 0:
                    break
                action = int(random.choice(valid_actions))
                next_state, done, winner = env.play(action, player_turn)
                state = next_state
                player_turn = 1

        epsilon = max(epsilon_end, epsilon - epsilon_decay)

        if (ep + 1) % max(1, (episodes // 10)) == 0:
            print(f"Episode {ep+1}/{episodes}, epsilon={epsilon:.3f}")

    return model

def play_vs_human(model, board_size=3):
    env = TicTacToeEnv(board_size)
    while True:
        state = env.reset()
        done = False
        player_turn = 1 

        print("\nNew game started! (You played O, AI played X)")
        print("1 2 3")
        print("4 5 6")
        print("7 8 9")
        render_board(state, board_size)

        while not done:
            if player_turn == 1:
                valid_actions = env.available_actions()
                action = select_action(model, state, valid_actions, epsilon=0.0)
                print("AI thinking...")
                state, done, winner = env.play(action, 1)
                render_board(state, board_size)
                if done:
                    break
                player_turn = -1
            else:
                while True:
                    try:
                        move = int(input("Your turn (1-9 enter): "))
                    except ValueError:
                        print("Enter number(1-9).")
                        continue

                    idx = move - 1
                    if idx < 0 or idx >= env.n_cells:
                        print("Wrong move, try again(1-9).")
                        continue
                    if env.board[idx] != 0:
                        print("This area is full, try again.")
                        continue
                    break

                state, done, winner = env.play(idx, -1)
                render_board(state, board_size)
                if done:
                    break
                player_turn = 1

        if winner == 1:
            print("AI win!")
        elif winner == -1:
            print("You win!")
        else:
            print("Draw!")

        again = input("Do you want play again? (y/n): ").strip().lower()
        if again != "y":
            print("Thanks for playing!")
            break

if __name__ == "__main__":
    board_size = 3

    print("Training AI for 3x3 Tic-Tac-Toe...")
    model_3x3 = train_tictactoe(board_size=board_size, episodes=3000)

    print("\nTraining is over! Now you can play with the AI.")
    play_vs_human(model_3x3, board_size=board_size)
