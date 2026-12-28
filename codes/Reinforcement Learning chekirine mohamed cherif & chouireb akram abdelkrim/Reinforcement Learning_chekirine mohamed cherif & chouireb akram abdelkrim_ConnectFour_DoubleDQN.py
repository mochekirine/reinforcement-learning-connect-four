"""
Reinforcement Learning - Connect Four Double Deep Q-Learning (Double DQN)
Students: Chekirine Mohamed Cherif  /  Chouireb Akram Abdelkrim
Extracted automatically from the .ipynb notebook (same code, cell by cell).

IMPORTANT - NO DATASET:
  This code contains NO pre-existing dataset: no CSV/JSON/file is loaded,
  nothing is downloaded. The agent learns ONLY from the games it plays
  itself: every episode is generated live by the ConnectFour simulator
  coded in Part 2, and each move (state, action, reward, next_state)
  is stored in the in-memory ReplayBuffer (Part 4) created during the run.
  The only .pt file (connect4_dqn.pt) is saved BY this training itself.
"""


# ====================================================================
# Notebook code cell 2
# ====================================================================
# ============================================================
# PART 1 - IMPORTS AND HYPER-PARAMETERS
# All the numbers you may want to change are in the CONFIG dict.
# ============================================================
# pip install torch numpy matplotlib ipywidgets  (run once; in the notebook this is the '!pip install' line)

import random, copy, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

CONFIG = dict(
    num_episodes   = 8000,    # number of training games (more = stronger; 8000 is ~10-15 min on a Colab GPU)
    batch_size     = 128,     # samples per gradient step
    lr             = 5e-4,    # Adam learning rate
    gamma          = 0.99,    # discount: a win in 3 moves is worth slightly more than a win in 10
    tau            = 0.005,   # soft update speed of the target network
    buffer_size    = 100_000, # replay memory capacity (before mirror augmentation)
    warmup         = 1_000,   # start learning once the memory holds this many moves
    train_every    = 2,       # one gradient step every N moves
    eps_start      = 1.0,     # exploration at the first game
    eps_end        = 0.05,    # exploration at the end
    eps_frac       = 0.7,     # epsilon reaches eps_end after this fraction of the games
    eval_every     = 500,     # evaluate every N games
    eval_games     = 100,     # games per evaluation opponent
    snapshot_every = 500,     # refresh the "old self" opponent every N games
    # probability of each kind of training opponent (must sum to 1)
    opp_mix = dict(self=0.45, heuristic=0.30, snapshot=0.15, random=0.10),
    save_path      = "connect4_dqn.pt",
)


# ====================================================================
# Notebook code cell 4
# ====================================================================
# ============================================================
# PART 2 - CONNECT FOUR ENVIRONMENT
# Board: 6 rows x 7 columns. +1 = first player (red), -1 = second player (yellow).
# KEY IDEA: get_state() always returns the board from the point of view of the
# player who is about to move -> channel 0 = "my" pieces, channel 1 = "their" pieces.
# This way ONE network can play both sides.
# ============================================================
class ConnectFour:
    ROWS, COLS = 6, 7

    def __init__(self):
        self.reset()

    def reset(self):
        self.board = np.zeros((self.ROWS, self.COLS), dtype=np.int8)
        self.current_player = 1       # +1 starts
        self.last_move = None         # (row, col) of the last piece, used by the interface
        self.winner = 0               # 0 = nobody (yet), +1 / -1 = winner
        self.win_cells = []           # the 4+ winning cells (for highlighting)
        self.game_over = False
        return self.get_state()

    # ---------- observation ----------
    def get_state(self):
        me = self.current_player
        return np.stack([(self.board == me), (self.board == -me)]).astype(np.float32)

    def valid_mask(self):
        return self.board[0] == 0                         # column is playable if its top cell is empty

    def valid_actions(self):
        return [c for c in range(self.COLS) if self.board[0, c] == 0]

    # ---------- helpers ----------
    def drop_row(self, col, board=None):
        """Row where a piece dropped in `col` lands (None if the column is full)."""
        b = self.board if board is None else board
        for r in range(self.ROWS - 1, -1, -1):
            if b[r, col] == 0:
                return r
        return None

    @classmethod
    def line_through(cls, board, r, c, p):
        """Cells of a 4+ line of player p that goes through (r, c); empty list if none.
        Only checks the 4 directions around the last piece -> much faster than scanning the whole board."""
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            cells = [(r, c)]
            for sign in (1, -1):
                rr, cc = r + sign * dr, c + sign * dc
                while 0 <= rr < cls.ROWS and 0 <= cc < cls.COLS and board[rr, cc] == p:
                    cells.append((rr, cc))
                    rr += sign * dr
                    cc += sign * dc
            if len(cells) >= 4:
                return cells
        return []

    def would_win(self, col, player):
        """Would `player` win immediately by playing in `col`?"""
        r = self.drop_row(col)
        if r is None:
            return False
        b = self.board.copy()
        b[r, col] = player
        return len(self.line_through(b, r, col, player)) >= 4

    def gives_opponent_a_win(self, col):
        """After I play `col`, can the opponent win immediately? (used by the heuristic opponent)"""
        r = self.drop_row(col)
        if r is None:
            return False
        b = self.board.copy()
        b[r, col] = self.current_player
        opp = -self.current_player
        for c in range(self.COLS):
            rr = self.drop_row(c, b)
            if rr is not None:
                b2 = b.copy()
                b2[rr, c] = opp
                if len(self.line_through(b2, rr, c, opp)) >= 4:
                    return True
        return False

    # ---------- main API ----------
    def step(self, col):
        """Play `col` for the current player. Returns (reward, done).
        reward = +1 if the mover just won, otherwise 0 (a draw is also 0)."""
        r = self.drop_row(col)
        if r is None or self.game_over:
            raise ValueError(f"Illegal move: column {col}")
        p = self.current_player
        self.board[r, col] = p
        self.last_move = (r, col)

        cells = self.line_through(self.board, r, col, p)
        if cells:
            self.winner, self.win_cells, self.game_over = p, cells, True
            return 1.0, True
        if not self.valid_actions():                      # board full -> draw
            self.game_over = True
            return 0.0, True
        self.current_player = -p                          # pass the turn
        return 0.0, False


# ====================================================================
# Notebook code cell 6
# ====================================================================
# ============================================================
# PART 3 - Q-NETWORK (CNN)
# Input : tensor (2, 6, 7)  -> my pieces / their pieces
# Output: 7 numbers, the expected value (-1 = I lose ... +1 = I win) of playing each column.
# Three conv layers see local patterns (lines of 2, 3 of pieces, diagonals);
# the dense layers combine them into a decision.
# ============================================================
class DQN(nn.Module):
    def __init__(self, action_dim=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 6 * 7, 128), nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


# ====================================================================
# Notebook code cell 8
# ====================================================================
# ============================================================
# PART 4 - REPLAY MEMORY + DOUBLE-DQN AGENT
# ============================================================
class ReplayBuffer:
    """Circular memory stored in numpy arrays (fast and small).
    Every move is stored twice: as played and mirrored left<->right
    (Connect Four is symmetric, so the mirrored position is equally valid)."""
    def __init__(self, capacity):
        n = capacity * 2
        self.n, self.idx, self.size = n, 0, 0
        self.s  = np.zeros((n, 2, 6, 7), np.uint8)
        self.a  = np.zeros(n, np.int64)
        self.r  = np.zeros(n, np.float32)
        self.ns = np.zeros((n, 2, 6, 7), np.uint8)
        self.d  = np.zeros(n, np.float32)
        self.m  = np.zeros((n, 7), np.bool_)               # valid-move mask of the NEXT state

    def _put(self, s, a, r, ns, d, m):
        i = self.idx
        self.s[i], self.a[i], self.r[i], self.ns[i], self.d[i], self.m[i] = s, a, r, ns, d, m
        self.idx = (i + 1) % self.n
        self.size = min(self.size + 1, self.n)

    def add(self, s, a, r, ns, d, mask):
        self._put(s, a, r, ns, d, mask)
        self._put(s[:, :, ::-1], 6 - a, r, ns[:, :, ::-1], d, mask[::-1])   # mirrored copy

    def __len__(self):
        return self.size

    def sample(self, batch):
        i = np.random.randint(0, self.size, batch)
        t = lambda x, dt=torch.float32: torch.as_tensor(x[i], dtype=dt, device=device)
        return (t(self.s), t(self.a, torch.long).unsqueeze(1), t(self.r).unsqueeze(1),
                t(self.ns), t(self.d).unsqueeze(1), t(self.m, torch.bool))


class DQNAgent:
    def __init__(self, cfg=CONFIG):
        self.cfg = cfg
        self.policy_net = DQN().to(device)                 # the network we train
        self.target_net = DQN().to(device)                 # slow copy -> stable targets
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=cfg["lr"])
        self.memory = ReplayBuffer(cfg["buffer_size"])
        self.epsilon = cfg["eps_start"]
        self.losses = []

    # ----- acting -----
    @torch.no_grad()
    def q_values(self, state, valid_mask, net=None):
        """Q-values of the 7 columns; invalid columns are set to -inf."""
        net = net or self.policy_net
        q = net(torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
        return np.where(valid_mask, q, -np.inf)

    def select_action(self, state, valid_mask, eps=None, net=None):
        eps = self.epsilon if eps is None else eps
        if random.random() < eps:                           # explore
            return int(random.choice(np.flatnonzero(valid_mask)))
        return int(np.argmax(self.q_values(state, valid_mask, net)))   # exploit

    # ----- learning -----
    def train_step(self):
        c = self.cfg
        if len(self.memory) < max(c["batch_size"], c["warmup"]):
            return
        s, a, r, ns, d, nmask = self.memory.sample(c["batch_size"])

        q = self.policy_net(s).gather(1, a)                 # Q(s, a) predicted now

        with torch.no_grad():
            # Double DQN: policy net CHOOSES the best next move, target net EVALUATES it.
            # Invalid next moves are masked out.
            best = self.policy_net(ns).masked_fill(~nmask, -1e9).argmax(1, keepdim=True)
            next_q = self.target_net(ns).gather(1, best)
            # NEGAMAX target: after my move it is the OPPONENT's turn, so the value of the
            # next position for me is minus its value for him.  (d = 1 -> game ended, no future)
            target = r - c["gamma"] * (1 - d) * next_q

        loss = F.smooth_l1_loss(q, target)                  # Huber loss: robust to outliers
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()
        self.losses.append(loss.item())

        # soft update: target <- (1-tau)*target + tau*policy
        with torch.no_grad():
            for tp, pp in zip(self.target_net.parameters(), self.policy_net.parameters()):
                tp.mul_(1 - c["tau"]).add_(pp, alpha=c["tau"])

    # ----- save / load -----
    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path):
        self.policy_net.load_state_dict(torch.load(path, map_location=device))
        self.policy_net.eval()


# ====================================================================
# Notebook code cell 10
# ====================================================================
# ============================================================
# PART 5 - OPPONENTS
# A strong agent needs different kinds of opponents:
#   * random     : easy, teaches the basics
#   * heuristic  : always wins in 1 move if it can, always blocks, avoids blunders
#   * snapshot   : an older copy of the network itself
#   * self       : the current network plays both sides
# ============================================================
CENTER_WEIGHT = [3, 4, 5, 7, 5, 4, 3]       # central columns are more useful

def random_move(env):
    return random.choice(env.valid_actions())

def heuristic_move(env):
    valid = env.valid_actions()
    me, opp = env.current_player, -env.current_player
    for c in valid:                                          # 1) win if possible
        if env.would_win(c, me):
            return c
    for c in valid:                                          # 2) block the opponent's win
        if env.would_win(c, opp):
            return c
    safe = [c for c in valid if not env.gives_opponent_a_win(c)]   # 3) don't hand him a win
    pool = safe or valid
    return random.choices(pool, weights=[CENTER_WEIGHT[c] for c in pool])[0]   # 4) prefer the centre


def evaluate(agent, opponent_fn, n_games=100):
    """Greedy agent (epsilon = 0) vs `opponent_fn`. Half the games as first player, half as second."""
    env = ConnectFour()
    w = dr = l = 0
    for g in range(n_games):
        env.reset()
        agent_side = 1 if g % 2 == 0 else -1
        done = False
        while not done:
            if env.current_player == agent_side:
                a = agent.select_action(env.get_state(), env.valid_mask(), eps=0.0)
            else:
                a = opponent_fn(env)
            _, done = env.step(a)
        if env.winner == agent_side: w += 1
        elif env.winner == 0:        dr += 1
        else:                        l += 1
    return w / n_games, dr / n_games, l / n_games


# ====================================================================
# Notebook code cell 12
# ====================================================================
# ============================================================
# PART 6 - TRAINING
# For every game we pick an opponent type, then play move by move.
# IMPORTANT: every move of BOTH players is stored in memory, always from the point
# of view of the player who made it, with the negamax target of Part 4.
# ============================================================
def train(agent, cfg=CONFIG, verbose=True):
    env = ConnectFour()
    kinds, probs = zip(*cfg["opp_mix"].items())
    N = cfg["num_episodes"]
    eps_decay = (cfg["eps_end"] / cfg["eps_start"]) ** (1.0 / (cfg["eps_frac"] * N))

    snapshot = copy.deepcopy(agent.policy_net).eval()       # frozen "old self"
    history = dict(ep=[], vs_random=[], vs_heur=[], loss=[])
    best_score, moves, t0 = -1.0, 0, time.time()

    for ep in range(1, N + 1):
        agent.epsilon = max(cfg["eps_end"], cfg["eps_start"] * eps_decay ** ep)
        kind = random.choices(kinds, probs)[0]
        agent_side = random.choice([1, -1])                 # who is "the agent" this game
        state = env.reset()
        done = False

        while not done:
            mask = env.valid_mask()
            mover_is_agent = (kind == "self") or (env.current_player == agent_side)

            if mover_is_agent:
                action = agent.select_action(state, mask)
            elif kind == "random":
                action = random_move(env)
            elif kind == "heuristic":
                action = heuristic_move(env) if random.random() > 0.1 else random_move(env)
            else:                                           # snapshot
                action = agent.select_action(state, mask, eps=0.1, net=snapshot)

            reward, done = env.step(action)
            next_state = env.get_state()                    # already from the NEXT player's point of view
            agent.memory.add(state, action, reward, next_state, float(done), env.valid_mask())
            state = next_state

            moves += 1
            if moves % cfg["train_every"] == 0:
                agent.train_step()

        if ep % cfg["snapshot_every"] == 0:
            snapshot = copy.deepcopy(agent.policy_net).eval()

        if ep % cfg["eval_every"] == 0 or ep == N:
            wr, dr_, lr_ = evaluate(agent, random_move, cfg["eval_games"])
            wh, dh, lh = evaluate(agent, heuristic_move, cfg["eval_games"])
            loss = float(np.mean(agent.losses[-500:])) if agent.losses else float("nan")
            history["ep"].append(ep); history["vs_random"].append(wr)
            history["vs_heur"].append(wh); history["loss"].append(loss)
            score = wr + wh
            if score >= best_score:                         # keep the best model seen so far
                best_score = score
                agent.save(cfg["save_path"])
            if verbose:
                print(f"Game {ep:>5}/{N} | eps {agent.epsilon:.2f} | loss {loss:.4f} | "
                      f"win vs random {wr:.0%} | win vs heuristic {wh:.0%} "
                      f"(draw {dh:.0%}, loss {lh:.0%}) | {time.time()-t0:.0f}s")

    agent.load(cfg["save_path"])                            # go back to the best checkpoint
    return history


# ====================================================================
# Notebook code cell 14
# ====================================================================
# Run training / launch UI only when this file is executed directly:
if __name__ == "__main__":
    # ============================================================
    # PART 7 - RUN THE TRAINING + PLOT
    # Lower CONFIG["num_episodes"] in Part 1 for a quick test (e.g. 1000).
    # ============================================================
    env = ConnectFour()
    agent = DQNAgent()
    history = train(agent)

    plt.figure(figsize=(9, 4))
    plt.plot(history["ep"], history["vs_random"], marker="o", label="win rate vs random")
    plt.plot(history["ep"], history["vs_heur"], marker="o", label="win rate vs heuristic (win/block)")
    plt.xlabel("training games"); plt.ylabel("win rate"); plt.ylim(0, 1.02)
    plt.title("Learning progress (agent plays greedily, half the games as 2nd player)")
    plt.grid(alpha=.3); plt.legend(); plt.show()


# ====================================================================
# Notebook code cell 16
# ====================================================================
# Run training / launch UI only when this file is executed directly:
if __name__ == "__main__":
    # ============================================================
    # PART 8 - INTERACTIVE INTERFACE (uses the SAME trained agent)
    # Features: choose who starts, assist option, win highlighting, last-move marker,
    #           scoreboard, and a live bar chart of what the model thinks of each column.
    # ============================================================
    import ipywidgets as widgets
    from IPython.display import display

    class Connect4UI:
        CELL, GAP = 56, 6                                       # pixel sizes (used for the HTML and the buttons)
        RED, YELLOW, EMPTY = "#ef4444", "#facc15", "#e2e8f0"

        def __init__(self, agent):
            self.agent = agent
            self.env = ConnectFour()
            self.score = dict(you=0, ai=0, draw=0)
            self.human = 1                                      # +1 = you play first (red)
            self.q = None                                       # last Q-values shown in the bar chart

            W = self.CELL
            self.buttons = [widgets.Button(description=f"\u25bc {c+1}", button_style="primary",
                                           layout=widgets.Layout(width=f"{W}px", margin=f"0 {self.GAP}px 0 0"))
                            for c in range(7)]
            for c, b in enumerate(self.buttons):
                b.on_click(lambda _b, col=c: self.human_move(col))

            self.who = widgets.Dropdown(options=[("You start (red)", 1), ("AI starts (red)", -1)],
                                        value=1, description="Start:", layout=widgets.Layout(width="230px"))
            self.assist = widgets.Checkbox(value=False, indent=False,
                                           description="AI also uses a win/block check (extra safety)")
            self.show_q = widgets.Checkbox(value=True, indent=False, description="Show what the model thinks")
            self.new_btn = widgets.Button(description="New game", button_style="success",
                                          icon="refresh", layout=widgets.Layout(width="120px"))
            self.new_btn.on_click(lambda _b: self.new_game())
            self.show_q.observe(lambda _c: self.render(), names="value")

            self.status = widgets.HTML()
            self.scoreboard = widgets.HTML()
            self.board_html = widgets.HTML()

            pad = f"{self.GAP + 4}px"
            display(widgets.VBox([
                widgets.HBox([self.who, self.new_btn]),
                widgets.HBox([self.assist, self.show_q]),
                self.scoreboard, self.status,
                widgets.HBox(self.buttons, layout=widgets.Layout(padding=f"6px 0 0 {pad}")),
                self.board_html,
            ]))
            self.new_game()

        # ---------- game flow ----------
        def new_game(self):
            self.env.reset()
            self.q = None
            self.human = self.who.value
            if self.human == -1:                                # AI has the first move
                self.ai_move()
            self.render()

        def human_move(self, col):
            env = self.env
            if env.game_over or env.current_player != self.human:
                return
            if col not in env.valid_actions():
                self.render("\u26a0\ufe0f That column is full, choose another one.")
                return
            _, done = env.step(col)
            if not done:
                self.ai_move()
            self.render()
            if env.game_over:
                self.finish()

        def ai_move(self):
            env = self.env
            state, mask = env.get_state(), env.valid_mask()
            self.q = self.agent.q_values(state, mask)
            action = None
            if self.assist.value:                               # optional 1-move tactical check
                me, opp = env.current_player, -env.current_player
                action = next((c for c in env.valid_actions() if env.would_win(c, me)), None)
                if action is None:
                    action = next((c for c in env.valid_actions() if env.would_win(c, opp)), None)
            if action is None:
                action = int(np.argmax(self.q))                 # pure model decision
            env.step(action)

        def finish(self):
            if self.env.winner == self.human:      self.score["you"] += 1
            elif self.env.winner == 0:             self.score["draw"] += 1
            else:                                  self.score["ai"] += 1
            self.render()

        # ---------- drawing ----------
        def render(self, message=None):
            env, W, G = self.env, self.CELL, self.GAP
            win = set(env.win_cells)
            cells = ""
            for r in range(6):
                for c in range(7):
                    v = env.board[r, c]
                    color = self.EMPTY if v == 0 else (self.RED if v == 1 else self.YELLOW)
                    border = "4px solid #111827" if (r, c) in win else (
                             "4px solid #ffffff" if env.last_move == (r, c) else "4px solid transparent")
                    cells += (f"<div style='width:{W}px;height:{W}px;border-radius:50%;background:{color};"
                              f"box-sizing:border-box;border:{border};'></div>")
            board = (f"<div style='display:grid;grid-template-columns:repeat(7,{W}px);gap:{G}px;"
                     f"background:#1d4ed8;padding:{G+4}px;border-radius:14px;width:max-content;'>{cells}</div>")

            bars = ""
            if self.show_q.value and self.q is not None:
                qs = np.where(np.isfinite(self.q), self.q, -1.0)
                best = int(np.argmax(self.q))
                for c in range(7):
                    h = int((qs[c] + 1) / 2 * 50) + 2           # map [-1, 1] -> [2, 52] px
                    col = "#16a34a" if c == best else "#94a3b8"
                    txt = "full" if not np.isfinite(self.q[c]) else f"{self.q[c]:+.2f}"
                    bars += (f"<div style='width:{W}px;text-align:center;font:11px sans-serif;color:#334155;'>"
                             f"<div style='height:54px;display:flex;align-items:flex-end;justify-content:center;'>"
                             f"<div style='width:26px;height:{h}px;background:{col};border-radius:3px 3px 0 0;'></div></div>{txt}</div>")
                bars = (f"<div style='margin:6px 0 0 {G+4}px;font:12px sans-serif;color:#334155;'>"
                        f"AI's evaluation of its last decision (+1 = sure win, -1 = sure loss; green = chosen)</div>"
                        f"<div style='display:grid;grid-template-columns:repeat(7,{W}px);gap:{G}px;"
                        f"margin-left:{G+4}px;'>{bars}</div>")
            self.board_html.value = board + bars

            me = "red \U0001F534" if self.human == 1 else "yellow \U0001F7E1"
            if message:                       text = message
            elif env.game_over and env.winner == self.human:  text = "\U0001F389 <b>You won!</b>"
            elif env.game_over and env.winner == 0:           text = "\U0001F91D <b>Draw.</b>"
            elif env.game_over:               text = "\U0001F916 <b>The AI won.</b>"
            else:                             text = f"Your turn - you are {me}. Click a column button."
            self.status.value = f"<div style='font:15px sans-serif;margin:6px 0;'>{text}</div>"
            s = self.score
            self.scoreboard.value = (f"<div style='font:13px sans-serif;color:#475569;'>"
                                     f"Score - You: <b>{s['you']}</b> | AI: <b>{s['ai']}</b> | Draws: <b>{s['draw']}</b></div>")

            for c, b in enumerate(self.buttons):
                b.disabled = env.game_over or c not in env.valid_actions()


    ui = Connect4UI(agent)          # <- change `agent` if you loaded a model: agent.load("connect4_dqn.pt")
