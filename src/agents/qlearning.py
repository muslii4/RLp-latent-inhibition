from collections import defaultdict

import numpy as np
from minigrid.wrappers import FullyObsWrapper
from tqdm import tqdm

from environment import RoomEnvironment

env = FullyObsWrapper(RoomEnvironment(render_mode="human", key_present=False))
actions = [0, 1, 2, 3, 5]


def key(obs):
    return obs["image"].tobytes()


Q = defaultdict(lambda: np.zeros(len(actions)))
alpha, gamma = 0.1, 0.99
eps, eps_min, eps_decay = 1.0, 0.05, 0.999

for ep in tqdm(range(500)):
    obs, _ = env.reset(seed=0)
    s, done = key(obs), False
    while not done:
        if np.random.rand() < eps:
            a_idx = np.random.randint(0, len(actions))
            a = actions[a_idx]
        else:
            a = int(np.argmax(Q[s]))
        obs, r, term, trunc, _ = env.step(a)
        s2 = key(obs)
        target = float(r) + (0.0 if term else gamma * Q[s2].max())
        Q[s][a_idx] += alpha * (target - Q[s][a_idx])
        s = s2
        done = term or trunc
        if done:
            print("term" if term else "trunc")
    eps = max(eps_min, eps * eps_decay)
