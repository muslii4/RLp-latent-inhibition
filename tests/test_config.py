# Import third-party packages.
from omegaconf import OmegaConf

# Import local packages.
from src.config import config_from_mapping, load_config


def test_load_config_reads_qlearning_settings(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        """
seed_start: 1
seeds: 1
workers: 1
exposure_steps: [0]
training_steps: 10
checkpoints: 1
evaluation:
  episodes: 2
algorithm: qlearning
ppo:
  learning_rate: 0.001
  ent_coef: 0.01
  n_steps: 10
  batch_size: 5
qlearning:
  learning_rate: 0.2
  discount: 0.9
  epsilon: 1.0
  epsilon_min: 0.05
  epsilon_decay: 0.9
groups:
  - name: key_exposed
    key_present: true
"""
    )

    config = load_config(path)

    assert config.algorithm == "qlearning"
    assert config.qlearning is not None
    assert config.qlearning.learning_rate == 0.2
    assert config.qlearning.discount == 0.9
    assert config.qlearning.epsilon_decay == 0.9
    assert config_from_mapping(OmegaConf.load(path)) == config
