import numpy as np, os
from env_traffic import SimpleIntersectionEnv
import matplotlib.pyplot as plt

env = SimpleIntersectionEnv()
S = env.state_space()
A = env.action_space()
Q = np.zeros(S + (A,), dtype=float)
alpha, gamma, eps = 0.2, 0.95, 0.1

def choose(s):
    if np.random.rand() < eps:
        return np.random.randint(A)
    return np.argmax(Q[s])

rewards = []
for ep in range(600):
    s = env.reset(); done = False; total = 0.0
    while not done:
        a = choose(s)
        s2, r, done, _ = env.step(a)
        Q[s + (a,)] += alpha * (r + gamma * np.max(Q[s2]) - Q[s + (a,)])
        s = s2; total += r
    rewards.append(total)
    if (ep+1) % 50 == 0:
        print(f"Episode {ep+1}: return={total:.1f}")

os.makedirs("results", exist_ok=True)
plt.figure(); plt.plot(rewards); plt.xlabel("Episode"); plt.ylabel("Return")
plt.title("Q-learning on SimpleIntersectionEnv")
plt.savefig("results/learning_curve.png", dpi=160)
print("Saved results/learning_curve.png")
