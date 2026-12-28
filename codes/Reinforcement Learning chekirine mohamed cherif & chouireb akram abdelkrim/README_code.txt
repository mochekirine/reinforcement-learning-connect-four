Reinforcement Learning - Code submission
Students: Chekirine Mohamed Cherif / Chouireb Akram Abdelkrim
======================================================================

Contents
--------
1) Reinforcement Learning_chekirine mohamed cherif & chouireb akram abdelkrim_ConnectFour_DoubleDQN.ipynb
   The project notebook (8 parts: environment, CNN Q-network, Double DQN,
   opponents, training loop, results, interactive UI). Run top to bottom.

2) Reinforcement Learning_chekirine mohamed cherif & chouireb akram abdelkrim_ConnectFour_DoubleDQN.py
   The same code extracted as a single .py file (for reading / running
   outside Jupyter). Training + UI run only when executed as a script.

3) Rapport_Code_ConnectFour_DoubleDQN.pdf / .docx / .md
   Report explaining the code part by part (Arabic version).

4) Rapport_Code_ConnectFour_DoubleDQN_EN.pdf / .tex
   English version of the report, written in LaTeX (compile the .tex with
   pdflatex / xelatex / tectonic; it needs the two PNG figures in this folder).

5) Learning_Curve_8000_training_games.png + rl_loop_diagram.png
   Learning curve from the notebook's own training run (Part 7), and the
   agent-environment learning-loop diagram used in the reports.

IMPORTANT - NO DATASET IN THIS CODE
------------------------------------
There is NO pre-existing dataset in this project: no CSV / JSON / data file
is loaded and nothing is downloaded. The agent is trained ONLY from the games
it plays itself. Each training episode is generated live by the Connect Four
simulator coded in the notebook (Part 2); every move played
(state, action, reward, next_state, done) is stored in the in-memory
ReplayBuffer (Part 4) and sampled for learning. The only saved file,
connect4_dqn.pt, is written BY this training run (best checkpoint) - it is
the trained model, not training data. See the report, section 4, for details.

How to run
----------
- Google Colab / Jupyter: open the .ipynb and run all cells (GPU recommended).
- Default: 8000 training games (~8-15 min on a Colab GPU). For a quick test,
  lower CONFIG['num_episodes'] in Part 1 (e.g. 1000).
- Dependencies: torch, numpy, matplotlib, ipywidgets (installed by Part 1).
