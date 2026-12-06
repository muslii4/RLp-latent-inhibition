# Import standard library packages.
from collections import defaultdict

# Import third-party packages.
import numpy as np
from minigrid.wrappers import FullyObsWrapper
from tqdm import tqdm

# Import local packages.
from src.environment import RoomEnvironment

key_present = True
key_required = True
train_env = FullyObsWrapper(
    RoomEnvironment(key_present=key_present, key_required=key_required)
)
vis_env = FullyObsWrapper(
    RoomEnvironment(
        render_mode="human",
        key_present=key_present,
        key_required=key_required,
        max_steps=64,
    ),
)
actions = [0, 1, 2, 3, 5]


def key(obs):
    return obs["image"].tobytes()


Q = defaultdict(lambda: np.zeros(len(actions)))
alpha, gamma = 0.1, 0.99
eps, eps_min, eps_decay = 1.0, 0.05, 0.999

for ep in tqdm(range(5000)):
    if ep % 1000 == 0 and ep > 0:
        env = vis_env
        eps_val = eps_min
    else:
        env = train_env
        eps_val = eps

    obs, _ = env.reset(seed=42)
    s, done = key(obs), False
    while not done:
        if np.random.rand() < eps_val:
            a_idx = np.random.randint(0, len(actions))
            a = actions[a_idx]
        else:
            a_idx = int(np.argmax(Q[s]))
            a = actions[a_idx]
        obs, r, term, trunc, _ = env.step(a)
        s2 = key(obs)
        target = float(r) + (0.0 if term else gamma * Q[s2].max())
        Q[s][a_idx] += alpha * (target - Q[s][a_idx])
        s = s2
        done = term or trunc
        # if done:
        #     print("term" if term else "trunc")
    eps = max(eps_min, eps * eps_decay)
