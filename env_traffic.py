import numpy as np

class SimpleIntersectionEnv:
    def __init__(self, max_queue=20, lam_ns=0.6, lam_ew=0.4, green_throughput=2, episode_len=300):
        self.max_queue = max_queue
        self.lam_ns = lam_ns
        self.lam_ew = lam_ew
        self.green = green_throughput
        self.episode_len = episode_len
        self.reset()

    def reset(self):
        self.ns = 0; self.ew = 0; self.phase = 0; self.t = 0
        return self._obs()

    def step(self, action):
        if action == 1:
            self.phase = 1 - self.phase
        self.ns += np.random.poisson(self.lam_ns)
        self.ew += np.random.poisson(self.lam_ew)
        if self.phase == 0:
            self.ns = max(0, self.ns - self.green)
        else:
            self.ew = max(0, self.ew - self.green)
        self.ns = min(self.ns, self.max_queue)
        self.ew = min(self.ew, self.max_queue)
        self.t += 1
        done = self.t >= self.episode_len
        reward = -(self.ns + self.ew)
        return self._obs(), reward, done, {}

    def _obs(self):
        return (self.ns//2, self.ew//2, self.phase)

    def state_space(self):
        return (self.max_queue//2 + 1, self.max_queue//2 + 1, 2)

    def action_space(self):
        return 2
