# SmartCellRL: Reinforcement Learning for Adaptive Power Control in Multi-Cell Massive MIMO Networks
# Developed by Vivek Vignesh

"""
Minimal Algorithm Configurations for SmartCellRL
Compatible with current Ray RLlib version
"""

import numpy as np
from ray import air, tune
from ray.tune.registry import get_trainable_cls


class SmartCellRLConfigs:
    """Minimal algorithm configurations for SmartCellRL"""
    
    @staticmethod
    def get_enhanced_dqn_config():
        """Get optimized DQN configuration for SmartCell environment"""
        config = (
            get_trainable_cls("DQN")
            .get_default_config()
            .environment("SmartCell-v0")
            .framework("torch")
            .resources(num_gpus=1)
            .env_runners(num_gpus_per_env_runner=0.0)
            .training(
                lr=0.0005,
                gamma=0.99,
                train_batch_size=64,
                double_q=True,
                dueling=True,
            )
        )
        return config
    
    @staticmethod
    def get_enhanced_ppo_config():
        """Get optimized PPO configuration for SmartCell environment"""
        config = (
            get_trainable_cls("PPO")
            .get_default_config()
            .environment("SmartCell-v0")
            .framework("torch")
            .resources(num_gpus=0.5)
            .env_runners(
                num_env_runners=2,
                num_envs_per_env_runner=1,
                create_env_on_local_worker=True,
                rollout_fragment_length=200,
                num_gpus_per_env_runner=0.0,
            )
            .training(
                lr=0.0003,
                gamma=0.99,
                clip_param=0.2,
                train_batch_size=4000,
            )
        )
        return config
    
    @staticmethod
    def get_enhanced_r2d2_config():
        """Get optimized DQN configuration with R2D2-like features for SmartCell environment"""
        config = (
            get_trainable_cls("DQN")
            .get_default_config()
            .environment("SmartCell-v0")
            .framework("torch")
            .resources(num_gpus=1)
            .env_runners(num_gpus_per_env_runner=0.0)
            .training(
                lr=0.0001,
                gamma=0.99,
                train_batch_size=32,
                double_q=True,
                dueling=True,
                # R2D2-like features
                model={
                    "use_attention": True,
                    "fcnet_hiddens": [256, 128],
                    "fcnet_activation": "relu",
                },
            )
        )
        return config


def get_training_stop_criteria():
    """Get optimized training stop criteria"""
    return {
        "timesteps_total": 200000,
        "episode_reward_mean": 25.0,
        "training_iteration": 1000,
    }