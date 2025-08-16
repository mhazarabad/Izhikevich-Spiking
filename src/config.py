from dataclasses import dataclass
from typing import Dict, Tuple

@dataclass(frozen=True)
class NetworkConfig:
    """
    Network architecture parameters
    """
    N: int = 1000  # Total number of neurons
    Ne: int = 800  # Number of excitatory neurons (80%)
    Ni: int = 200  # Number of inhibitory neurons (20%)
    M: int = 100   # Number of synapses per neuron (~10% connectivity)
    D: int = 20    # Maximum delay for excitatory synapses (ms)

@dataclass(frozen=True)
class NeuronConfig:
    """
    Izhikevich neuron model parameters
    """
    # RS (Regular Spiking) parameters for excitatory neurons (from paper)
    RS_PARAMS: Tuple[float, float, float, float] = (0.02, 0.2, -65.0, 8.0)
    # FS (Fast Spiking) parameters for inhibitory neurons (from paper)
    FS_PARAMS: Tuple[float, float, float, float] = (0.1, 0.2, -65.0, 2.0)
    # Voltage threshold for spike (standard Izhikevich value)
    V_THRESH: float = 30.0
    # Initial conditions (slightly depolarized)
    V_INIT: float = -60.0
    U_INIT: float = -12.0  # 0.2 * V_INIT

@dataclass(frozen=True)
class SynapseConfig:
    """
    Synaptic weight and STDP parameters
    """
    # Initial weights (stronger E/I for more activity)
    W_EXC_INIT: float = 8.0    # Initial excitatory weight
    W_INH_INIT: float = -4.0   # Initial inhibitory weight (reduced to allow more activity)
    # Maximum excitatory weight (allows for potentiation)
    W_MAX: float = 12.0
    # STDP parameters (balanced for group formation)
    TAU_STDP: float = 20.0     # Time constant for STDP (ms)
    A_PLUS: float = 0.12       # LTP amplitude (increased)
    A_MINUS: float = 0.11      # LTD amplitude (slightly weaker to promote potentiation)
    WEIGHT_DRIFT: float = 0.01  # Small positive drift to prevent silencing
    UPDATE_INTERVAL: int = 1000  # Weight update interval (ms)

@dataclass(frozen=True)
class SimulationConfig:
    """
    Simulation parameters
    """
    DT: float = 0.5  # Integration time step (ms)
    T_TRAIN: int = 600000   # Training duration (ms) - 10 minutes
    T_TEST: int = 60000     # Test duration (ms) - 1 minute
    SEED: int = 42         # Random seed for reproducibility
    
    # Background input parameters (tuned for 2-7 Hz target rate)
    THALAMIC_RATE: float = 8.0    # Hz per neuron (increased for higher activity)
    THALAMIC_WEIGHT: float = 30.0  # Strength of thalamic input (increased for reliable spiking)

@dataclass(frozen=True)
class GroupConfig:
    """
    Polychronous group detection parameters
    """
    MIN_GROUP_SIZE: int = 3     # Reduced minimum size to detect smaller groups
    TIME_WINDOW: float = 50.0   # ms - reduced to focus on tighter sequences
    JITTER: float = 2.0         # ms - increased to allow more flexibility
    MIN_ACTIVATION_RATIO: float = 0.4  # Reduced threshold for activation detection

class Config:
    """
    Global configuration container
    """
    network = NetworkConfig()
    neuron = NeuronConfig()
    synapse = SynapseConfig()
    simulation = SimulationConfig()
    group = GroupConfig()
