# Q-Learning Taxi Agent

A tabular Q-learning agent that learns Gymnasium's **Taxi** environment from scratch: drive to the passenger, pick them up, and drop them at the right one of four locations in as few moves as possible.

![Python](https://img.shields.io/badge/python-3.10+-blue) ![Gymnasium](https://img.shields.io/badge/Gymnasium-Taxi-green) ![NumPy](https://img.shields.io/badge/NumPy-Q--table-013243)

![Trained agent](media/taxi_agent.gif)

## Results

After 5,000 training episodes, the greedy policy (no exploration) was evaluated on 1,000 episodes with seeds it never trained on:

| Metric | Value |
|---|---|
| Success rate | **100%** |
| Mean reward per episode | **7.91** |
| Mean steps per episode | **13.1** |
| Training time (CPU) | ~4 seconds |

For comparison, a random policy averages about −766 reward and finishes only ~6% of episodes within 200 steps, so the agent has learned a near-optimal route for every start state.

![Training curve](media/training_curve.png)

The curve starts deep in the negatives (illegal pick-ups and drop-offs cost −10 each, every move costs −1). It climbs as ε decays from 1.0 to 0.05 and settles just above zero. Training reward stays a little below the evaluation score because 5% of training moves are still random.

## How it works

- **State**: 500 discrete states (taxi row × column × passenger location × destination).
- **Actions**: 6 (south, north, east, west, pick up, drop off).
- **Q-table**: a 500 × 6 NumPy array of expected returns, initialised to zero.
- **Update rule** after each step:

  `Q(s, a) ← Q(s, a) + α · [r + γ · maxₐ′ Q(s′, a′) − Q(s, a)]`

  with no bootstrap from terminal states.
- **Exploration**: ε-greedy, ε decayed ×0.999 per episode down to 0.05.

| Hyperparameter | Value |
|---|---|
| Episodes | 5,000 |
| Learning rate α | 0.1 |
| Discount γ | 0.99 |
| ε start / decay / min | 1.0 / 0.999 / 0.05 |
| Max steps per episode | 200 |

## Run it

```bash
git clone https://github.com/aminishereai/Q-Learning-Taxi-Agent-.git
cd Q-Learning-Taxi-Agent-
pip install -r requirements.txt

python src/train_agent.py
```

This trains the agent, prints the evaluation above, saves `media/training_curve.png` and writes the Q-table to `q_table.npy`. Training is seeded, so results are reproducible.

The notebook in `notebooks/Q_learning.ipynb` walks through the same agent step by step and renders the demo video in `media/`.

> Gymnasium 1.4 renamed `Taxi-v3` to `Taxi-v4`. The script uses whichever one your install provides.

## Project structure

```
├── src/train_agent.py        # training, greedy evaluation, plotting
├── notebooks/Q_learning.ipynb
├── media/                    # training curve, demo GIF and MP4
└── requirements.txt
```

## Next steps

- SARSA and Expected SARSA on the same environment for comparison
- Move from a table to function approximation (see my [CartPole DQN](https://github.com/aminishereai/cartpole-dqn-))

## Author

Built by [Amin Giri](https://github.com/aminishereai).
