# SmartCellRL: Reinforcement Learning for Adaptive Power Control in Multi-Cell Massive MIMO Networks
# Developed by Vivek Vignesh

"""
Implementation of Enhanced Multi-Cell Smart Cell Environment with Dynamic Conditions
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from . import network_utils
import random


class SmartCellEnv(gym.Env):
    def __init__(
        self, 
        N=7, 
        M=32, 
        K=10, 
        Ns=10, 
        min_P=-20, 
        max_P=23, 
        num_P=10, 
        dtype=np.float32,
        enable_mobility=True,
        enable_traffic_patterns=True,
        enable_channel_aging=True,
        enable_interference_coordination=True
    ):
        """
        Initialize the enhanced SmartCell environment
        
        Args:
            N: Number of cells/base stations
            M: Number of antennas per base station
            K: Number of users per cell
            Ns: Number of channel samples
            min_P: Minimum transmission power [dBm]
            max_P: Maximum transmission power [dBm]
            num_P: Number of discrete power levels
            dtype: Data type for computations
            enable_mobility: Enable user mobility simulation
            enable_traffic_patterns: Enable dynamic traffic patterns
            enable_channel_aging: Enable channel aging effects
            enable_interference_coordination: Enable advanced interference coordination
        """
        self.dtype = dtype
        self.N = N  # number of cells
        self.M = M  # number of BS transmission antennas
        self.K = K  # number of UEs in a cell
        self.Ns = Ns  # number of samples
        self.min_P = min_P  # minimum transmission power [dBm]
        self.max_P = max_P  # maximum transmission power [dBm]
        self.num_P = num_P  # number of action space
        
        # Enhanced features
        self.enable_mobility = enable_mobility
        self.enable_traffic_patterns = enable_traffic_patterns
        self.enable_channel_aging = enable_channel_aging
        self.enable_interference_coordination = enable_interference_coordination
        
        # Initialize the action space and enhanced observation space
        self.action_value = self.get_power()  # power set
        self.action_num = len(self.action_value)
        self.action_space = spaces.Discrete(self.action_num)
        self.action_length = self.action_num
        
        # Enhanced observation space: [power, sinr, sum_rate, interference, mobility_factor, traffic_load, channel_age]
        self.observation_space = spaces.Box(
            low=np.array([
                self.min_P, 
                -100.0, 
                -100.0, 
                0.0,  # interference
                0.0,  # mobility factor
                0.0,  # traffic load
                0.0   # channel age
            ], dtype=self.dtype),
            high=np.array([
                self.max_P, 
                100.0, 
                100.0, 
                100.0,  # interference
                1.0,  # mobility factor
                1.0,  # traffic load
                1.0   # channel age
            ], dtype=self.dtype),
            dtype=dtype,
        )

        # Initialize enhanced state variables
        self.state = None
        self.downlink_rate = None
        self.rate_list = []
        self.count = 0
        
        # Enhanced environment dynamics
        self.mobility_factor = 0.0  # 0 = static, 1 = high mobility
        self.traffic_load = 0.5  # 0 = low traffic, 1 = high traffic
        self.channel_age = 0.0  # 0 = fresh channel, 1 = aged channel
        self.interference_history = []
        self.power_history = []
        
        # Dynamic parameters
        self.time_step = 0
        self.channel_update_interval = 5  # Update channel every 5 steps
        self.traffic_pattern_phase = 0.0  # Phase for traffic pattern simulation
        
        # Initialize the channel matrices
        self.H, self.H_gain = network_utils.get_local_scatter(
            self.N, self.M, self.K, self.Ns
        )
        self.precoding = network_utils.antenna_selection(self.H, ant_sel=False)
        
        # Initialize mobility and traffic patterns
        if self.enable_mobility:
            self.user_positions = self._initialize_user_positions()
            self.mobility_speed = np.random.uniform(0.1, 0.5, (self.N, self.K))
        
        if self.enable_traffic_patterns:
            self.traffic_demands = np.random.uniform(0.1, 1.0, (self.N, self.K))

    def _initialize_user_positions(self):
        """Initialize random user positions within cells"""
        positions = np.random.uniform(-50, 50, (self.N, self.K, 2))  # 2D positions
        return positions

    def _update_mobility(self):
        """Update user positions based on mobility model"""
        if not self.enable_mobility:
            return
            
        # Random walk mobility model
        movement = np.random.normal(0, 0.5, (self.N, self.K, 2))
        self.user_positions += movement * self.mobility_speed[:, :, np.newaxis]
        
        # Keep users within cell boundaries
        self.user_positions = np.clip(self.user_positions, -50, 50)
        
        # Update mobility factor based on movement
        avg_movement = np.mean(np.linalg.norm(movement, axis=2))
        self.mobility_factor = min(1.0, avg_movement * 2.0)

    def _update_traffic_patterns(self):
        """Update traffic patterns based on time and user behavior"""
        if not self.enable_traffic_patterns:
            return
            
        # Simulate time-varying traffic patterns
        self.traffic_pattern_phase += 0.1
        base_traffic = 0.5 + 0.3 * np.sin(self.traffic_pattern_phase)
        
        # Add random variations
        noise = np.random.normal(0, 0.1, (self.N, self.K))
        self.traffic_demands = np.clip(base_traffic + noise, 0.1, 1.0)
        
        # Update overall traffic load
        self.traffic_load = np.mean(self.traffic_demands)

    def _update_channel_aging(self):
        """Update channel aging effects"""
        if not self.enable_channel_aging:
            return
            
        # Channel aging increases over time
        self.channel_age = min(1.0, self.time_step * 0.01)
        
        # Periodically update channel matrices
        if self.time_step % self.channel_update_interval == 0:
            self.H, self.H_gain = network_utils.get_local_scatter(
                self.N, self.M, self.K, self.Ns
            )
            self.precoding = network_utils.antenna_selection(self.H, ant_sel=False)

    def get_power(self):
        """Generate power levels with enhanced granularity"""
        power_set = np.hstack([
            np.zeros((1), dtype=self.dtype),
            1e-3 * pow(10.0, np.linspace(self.min_P, self.max_P, self.num_P - 1) / 10.0),
        ])
        return power_set

    def get_rate(self, channel, precoding, power):
        """
        Calculate enhanced downlink user-rate with dynamic conditions
        
        Args:
            channel: channel matrix
            precoding: precoding matrix
            power: power allocation
            
        Returns:
            rate: downlink user-rate [bits/s/Hz]
        """
        H, V = channel, precoding
        W = network_utils.complex_normalize(V, -1)

        interval, N, K, M = H.shape[0], H.shape[1], H.shape[3], H.shape[4]
        intercell_intf = np.zeros((N, K))
        intracell_intf = np.zeros((interval, N, K))
        sig = np.zeros((interval, N, K), dtype=self.dtype)

        # Apply channel aging effects
        if self.enable_channel_aging:
            aging_factor = 1.0 - 0.3 * self.channel_age
            H = H * aging_factor

        # Apply mobility effects
        if self.enable_mobility:
            mobility_factor = 1.0 - 0.2 * self.mobility_factor
            H = H * mobility_factor

        for n in range(interval):
            for l in range(N):
                H_l = H[n, l]  # (N, K, M)
                for k in range(K):
                    w_l = W[n, l]  # (K, M)
                    H_llk = H_l[l, k]  # (M, ) the channel between l-th BS to user k
                    p_l = np.abs(np.dot(w_l.conj(), H_llk)) ** 2
                    sig[n, l, k] = p_l[k]
                    intracell_intf[n, l, k] = p_l.sum() - p_l[k]
                    
                    if N > 1:
                        idx_othercell = list(range(N))
                        idx_othercell.remove(l)
                        H_intercell = H[n, idx_othercell, l : l + 1, k]
                        w_intercell = W[n, idx_othercell]
                        p_inter = np.abs(w_intercell @ H_intercell.swapaxes(-1, -2)) ** 2
                        intercell_intf[l, k] = intercell_intf[l, k] + p_inter.sum() / interval

        # Enhanced interference calculation with coordination
        if self.enable_interference_coordination:
            coordination_factor = 0.8  # Reduce interference through coordination
            intercell_intf *= coordination_factor

        int_noise = power * intercell_intf + power * intracell_intf + 1
        self.sinr = power * sig / int_noise

        # Apply traffic demand scaling
        if self.enable_traffic_patterns:
            rate = np.log2(1 + self.sinr).mean(axis=0) * self.traffic_demands
        else:
            rate = np.log2(1 + self.sinr).mean(axis=0)

        return rate

    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]:
        """
        Reset the enhanced environment to initial state
        """
        super().reset(seed=seed)

        # Reset dynamic parameters
        self.time_step = 0
        self.mobility_factor = 0.0
        self.traffic_load = 0.5
        self.channel_age = 0.0
        self.traffic_pattern_phase = 0.0
        
        # Initialize the channel matrices
        self.H, self.H_gain = network_utils.get_local_scatter(
            self.N, self.M, self.K, self.Ns
        )
        self.precoding = network_utils.antenna_selection(self.H, ant_sel=False)

        # Initialize mobility and traffic
        if self.enable_mobility:
            self.user_positions = self._initialize_user_positions()
            self.mobility_speed = np.random.uniform(0.1, 0.5, (self.N, self.K))
        
        if self.enable_traffic_patterns:
            self.traffic_demands = np.random.uniform(0.1, 1.0, (self.N, self.K))

        # Reset counters and history
        self.count = 0
        self.rate_list = []
        self.interference_history = []
        self.power_history = []
        self.action_length = self.action_num

        # Initialize enhanced state
        self.state = np.array([
            0.0,  # power
            0.0,  # sinr
            0.0,  # sum_rate
            0.0,  # interference
            0.0,  # mobility_factor
            0.5,  # traffic_load
            0.0   # channel_age
        ], dtype=self.dtype)

        info = {
            "mobility_factor": self.mobility_factor,
            "traffic_load": self.traffic_load,
            "channel_age": self.channel_age
        }

        return self.state, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one step in the enhanced environment
        """
        assert self.state is not None, "Call reset before using step method."

        power = self.action_value[action]
        self.time_step += 1

        # Update dynamic conditions
        self._update_mobility()
        self._update_traffic_patterns()
        self._update_channel_aging()

        # Calculate rates with enhanced conditions
        downlink_rate = self.get_rate(self.H, self.precoding, power)
        self.rate_list.append(downlink_rate)
        self.power_history.append(power)

        # Calculate enhanced metrics
        mean_rate = np.mean(downlink_rate)
        avg_interference = np.mean(self.sinr) if hasattr(self, 'sinr') else 0.0
        self.interference_history.append(avg_interference)

        # Update enhanced state
        self.state = np.array([
            power,                    # current power
            np.mean(self.sinr),      # average SINR
            mean_rate,              # sum rate
            avg_interference,       # interference level
            self.mobility_factor,   # mobility factor
            self.traffic_load,      # traffic load
            self.channel_age        # channel age
        ], dtype=self.dtype)

        # Enhanced reward calculation
        reward = self._calculate_enhanced_reward(mean_rate, power, avg_interference)

        self.action_length -= 1
        self.count += 1

        terminated = self.action_length <= 0
        truncated = self.action_length <= 0

        info = {
            "downlink_rate": downlink_rate,
            "mobility_factor": self.mobility_factor,
            "traffic_load": self.traffic_load,
            "channel_age": self.channel_age,
            "interference_level": avg_interference,
            "power_efficiency": mean_rate / (power + 1e-6)
        }

        return self.state, reward, terminated, truncated, info

    def _calculate_enhanced_reward(self, mean_rate, power, interference):
        """
        Calculate enhanced reward with multiple objectives
        """
        # Base reward: throughput
        throughput_reward = mean_rate
        
        # Power efficiency penalty
        power_penalty = 0.1 * power * self.N * self.K
        
        # Interference penalty
        interference_penalty = 0.05 * interference
        
        # Mobility penalty (higher mobility = more challenging)
        mobility_penalty = 0.02 * self.mobility_factor
        
        # Traffic satisfaction bonus
        traffic_bonus = 0.1 * self.traffic_load
        
        # Channel aging penalty
        aging_penalty = 0.03 * self.channel_age
        
        # Fairness bonus (encourage balanced rates across cells)
        if len(self.rate_list) > 1:
            rate_variance = np.var([np.mean(r) for r in self.rate_list[-5:]])
            fairness_bonus = 0.05 * (1.0 - min(1.0, rate_variance))
        else:
            fairness_bonus = 0.0
        
        # Stability bonus (reward consistent performance)
        if len(self.power_history) > 3:
            power_stability = 1.0 - np.std(self.power_history[-3:]) / (np.mean(self.power_history[-3:]) + 1e-6)
            stability_bonus = 0.02 * max(0, power_stability)
        else:
            stability_bonus = 0.0
        
        total_reward = (
            throughput_reward 
            - power_penalty 
            - interference_penalty 
            - mobility_penalty 
            + traffic_bonus 
            - aging_penalty 
            + fairness_bonus 
            + stability_bonus
        )
        
        return float(total_reward)

    def get_env_info(self):
        """Get comprehensive environment information"""
        return {
            "observation_space_dim": self.observation_space.shape[0],
            "action_space_size": self.action_num,
            "features_enabled": {
                "mobility": self.enable_mobility,
                "traffic_patterns": self.enable_traffic_patterns,
                "channel_aging": self.enable_channel_aging,
                "interference_coordination": self.enable_interference_coordination
            },
            "current_state": {
                "mobility_factor": self.mobility_factor,
                "traffic_load": self.traffic_load,
                "channel_age": self.channel_age,
                "time_step": self.time_step
            }
        }