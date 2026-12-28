# Reinforcement Learning — Connect Four Double Deep Q-Learning

**Students:** Chekirine Mohamed Cherif · Chouireb Akram Abdelkrim

A Double Deep Q-Learning (Double DQN) agent that learns to play Connect Four
($6 \times 7$ board) from scratch, implemented in PyTorch.

## Structure

```
codes/
  Reinforcement Learning chekirine mohamed cherif & chouireb akram abdelkrim/
    ..._ConnectFour_DoubleDQN.ipynb        # project notebook (8 parts: env, CNN, Double DQN, opponents, training, UI)
    ..._ConnectFour_DoubleDQN.py           # same code extracted as a single .py file
    Rapport_Code_ConnectFour_DoubleDQN_EN.pdf / .tex   # English code report (LaTeX)
    Rapport_Code_ConnectFour_DoubleDQN.pdf / .docx / .md  # Arabic code report
    Learning_Curve_8000_training_games.png
    rl_loop_diagram.png
    README_code.txt
presentations/
  Reinforcement Learning chekirine mohamed cherif & chouireb akram abdelkrim/
    ..._Presentation.html                  # 26-slide interactive presentation
    README_presentation.txt
```

## Important: there is no dataset

This project contains **no pre-existing dataset** — no data file is loaded and
nothing is downloaded. The agent is trained **only from the games it plays
itself**: each episode is generated live by the Connect Four simulator coded in
the notebook, and every move `(state, action, reward, next_state)` is stored in
an in-memory replay buffer created during the run. The only saved file,
`connect4_dqn.pt`, is written by the training itself (best checkpoint). See
Section 4 of the English report for the full explanation and audit, and
Section 4 of the Arabic report (القسم ٤: لا يوجد Dataset).

## How to run

Open the `.ipynb` in Google Colab or Jupyter (GPU recommended) and run all
cells top to bottom. Default training is 8,000 games (~8–15 min on a Colab
GPU); lower `CONFIG['num_episodes']` in Part 1 for a quick test.

## Recorded results

From the notebook's own training run (8,000 games, CUDA, 503 s):

| Games | Win vs random | Win vs heuristic |
|------:|--------------:|-----------------:|
| 500   | 98%           | 48%              |
| 4000  | 100%          | 54%              |
| 8000  | **99%**       | **72%**          |

## Presentation

Open the `.html` file in `presentations/…` in any browser (internet
recommended for its CDN libraries) and use the on-slide navigation.
Part I (slides 1–20): RL foundations after Sutton & Barto (2nd Ed.).
Part II (slides 21–26): applied project.
