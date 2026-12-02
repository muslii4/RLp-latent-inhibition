# Import third-party packages.
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

# Import local packages.
from src.agents.neural import KeyRoomObservation
from src.environment import RoomEnvironment

SEEDS = [42, 43]
EXPOSURE_STEPS = 10000
TRAINING_STEPS = 10000
CHECKPOINTS = 10

# First run had latent inhibition
# second run was the opposite, pre-exposed agents learned faster
# training parameters number of seeds and steps affect it
# more testss


def evaluate(model, env):
    goals = 0
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        done = False
        terminated = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(int(action.item()))
            done = terminated or truncated

        if terminated:
            goals += 1

    return goals / 10


def learning_curve(key_present, seed):
    exposure = KeyRoomObservation(RoomEnvironment(key_present=key_present))
    training = KeyRoomObservation(RoomEnvironment(key_required=True))
    evaluation = KeyRoomObservation(RoomEnvironment(key_required=True))
    model = PPO(
        "MlpPolicy",
        exposure,
        learning_rate=0.001,
        ent_coef=0.01,
        n_steps=1000,
        batch_size=100,
        seed=seed,
    )

    print("Pre exposure training")
    model.learn(EXPOSURE_STEPS)
    model.set_env(training)

    print("Locked room training")
    rates = [evaluate(model, evaluation)]

    for i in range(CHECKPOINTS):
        model.learn(TRAINING_STEPS, reset_num_timesteps=False)
        rate = evaluate(model, evaluation)
        rates.append(rate)
        print(f"Steps: {(i + 1) * TRAINING_STEPS}, Success: {rate:.0%}")
    return rates


steps = np.arange(CHECKPOINTS + 1) * TRAINING_STEPS
for key_present, label in [(True, "Pre-exposed"), (False, "Control")]:
    curves = []
    for seed in SEEDS:
        print(f"\n{label}, seed {seed}")
        curves.append(learning_curve(key_present, seed))

    plt.plot(steps, np.mean(curves, axis=0), marker="o", label=label)

plt.xlabel("Locked room training steps")
plt.ylabel("Success rate")
plt.legend()
plt.show()
