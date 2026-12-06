import numpy as np

from src.environment import RoomEnvironment


def test_distance_handles_dropped_key():
    env = RoomEnvironment(key_required=True)
    env.reset(seed=0)
    # Simulate MiniGrid's drop behaviour: cur_pos becomes a numpy array.
    if env._key and env._key.cur_pos:
        env._key.cur_pos = np.array(env._key.cur_pos)
        assert env._remaining_distance() < float("inf")
