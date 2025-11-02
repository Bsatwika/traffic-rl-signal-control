# Intelligent Traffic Flow Optimization using Reinforcement Learning

Minimal, runnable Q-learning prototype that learns signal timing at a single intersection to reduce average queue length.
This light-weight sim uses stochastic arrivals on N/S/E/W and learns when to switch phases.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_qlearning.py
# See results/ for plots
```
