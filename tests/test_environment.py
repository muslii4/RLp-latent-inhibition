import numpy as np

from src.environment import RoomEnvironment
from src.observations import KeyRoomObservation


def test_door_starts_closed_in_exposure_and_target():
    exposure = RoomEnvironment(key_present=True, door_open=False)
    target = RoomEnvironment(key_required=True)
    exposure.reset(seed=0)
    target.reset(seed=0)

    assert not exposure._door.is_open
    assert not exposure._door.is_locked
    assert not target._door.is_open
    assert target._door.is_locked


def test_closed_unlocked_door_distance_is_finite():
    env = RoomEnvironment(key_present=True, door_open=False)
    env.reset(seed=0)

    assert env._remaining_distance() < float("inf")


def test_closed_door_observation_matches_locked_target():
    exposure = KeyRoomObservation(RoomEnvironment(key_present=True, door_open=False))
    target = KeyRoomObservation(RoomEnvironment(key_required=True))

    exposure_obs, _ = exposure.reset(seed=42)
    target_obs, _ = target.reset(seed=42)

    np.testing.assert_array_equal(exposure_obs, target_obs)


def test_closing_unlocked_door_increases_remaining_distance():
    env = RoomEnvironment(key_required=True)
    env.reset(seed=0)
    env._door.is_locked = False
    env._door.is_open = True
    open_distance = env._remaining_distance()

    env._door.is_open = False
    closed_distance = env._remaining_distance()

    assert closed_distance > open_distance


def test_distance_handles_dropped_key():
    env = RoomEnvironment(key_required=True)
    env.reset(seed=0)
    # Simulate MiniGrid's drop behaviour: cur_pos becomes a numpy array.
    if env._key and env._key.cur_pos:
        env._key.cur_pos = np.array(env._key.cur_pos)
        assert env._remaining_distance() < float("inf")
