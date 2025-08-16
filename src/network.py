from typing import Dict, List, Tuple
import numpy as np
from dataclasses import dataclass

from .config import Config

@dataclass
class NetworkState:
    """
    State variables for the neural network
    """
    weights_exc: np.ndarray  # Excitatory weights [N, M]
    weights_inh: np.ndarray  # Inhibitory weights [N, M]
    delays: np.ndarray      # Synaptic delays [N, M]
    targets: np.ndarray     # Postsynaptic targets [N, M]
    pre_indices: Dict[int, np.ndarray]  # Presynaptic indices for each neuron
    stdp_traces: np.ndarray  # STDP traces for each neuron
    weight_changes: np.ndarray  # Accumulated weight changes

class Network:
    """
    Neural network with STDP and delayed synaptic transmission
    """
    
    def __init__(self, config: Config = Config()):
        self.config = config
        self._initialize_connectivity()
        self._initialize_delays()
        self._initialize_weights()
        self._initialize_stdp()
        
    def _initialize_connectivity(self) -> None:
        n, m = self.config.network.N, self.config.network.M
        ne = self.config.network.Ne
        
        targets = np.zeros((n, m), dtype=np.int32)
        
        # For each neuron
        for i in range(n):
            if i < ne:  # Excitatory neurons can connect to any neuron
                # Ensure some local connectivity by biasing connections
                # Ensure at least some local targets are available
                radius = m//4
                while True:
                    local_range = (max(0, i - radius), min(n, i + radius))
                    if local_range[1] > local_range[0]: break
                    radius += m//4
                
                local_pool = np.arange(local_range[0], local_range[1])
                local_size = min(m//2, len(local_pool))
                distant_size = m - local_size
                
                # Sample local targets
                local_targets = np.random.choice(
                    local_pool, size=local_size,
                    replace=len(local_pool) < local_size
                )
                
                # Sample distant targets
                distant_pool = np.setdiff1d(np.arange(n), local_pool)
                if len(distant_pool) < distant_size:
                    # If not enough distant targets, use all neurons
                    distant_targets = np.random.choice(n, size=distant_size, replace=True)
                else:
                    distant_targets = np.random.choice(distant_pool, size=distant_size, replace=False)
                    
                targets[i] = np.concatenate([local_targets, distant_targets])
            else:  # Inhibitory neurons only connect to excitatory neurons
                # Inhibitory neurons target nearby excitatory neurons more frequently
                # Ensure at least some local targets are available
                radius = m//4
                while True:
                    local_range = (max(0, i - radius), min(ne, i + radius))
                    if local_range[1] > local_range[0]: break
                    radius += m//4
                
                local_pool = np.arange(local_range[0], local_range[1])
                local_size = min(m//2, len(local_pool))
                distant_size = m - local_size
                
                # Sample local targets
                local_targets = np.random.choice(
                    local_pool, size=local_size, 
                    replace=len(local_pool) < local_size
                )
                
                # Sample distant targets from excitatory population
                distant_pool = np.setdiff1d(np.arange(ne), local_pool)
                if len(distant_pool) < distant_size:
                    # If not enough distant targets, use all neurons
                    distant_targets = np.random.choice(ne, size=distant_size, replace=True)
                else:
                    distant_targets = np.random.choice(distant_pool, size=distant_size, replace=False)
                    
                targets[i] = np.concatenate([local_targets, distant_targets])
                
        self.state = NetworkState(
            weights_exc=np.zeros((n, m)),
            weights_inh=np.zeros((n, m)),
            delays=np.zeros((n, m), dtype=np.int32),
            targets=targets,
            pre_indices={},
            stdp_traces=np.zeros(n),
            weight_changes=np.zeros((n, m))
        )
        
        # Build reverse connectivity lookup
        self._build_pre_indices()
        
    def _build_pre_indices(self) -> None:
        """
        Create reverse lookup of presynaptic connections
        """
        n = self.config.network.N
        ne = self.config.network.Ne
        
        # For each neuron, find all excitatory presynaptic partners
        for j in range(n):
            pre = []
            for i in range(ne):  # Only excitatory neurons
                if j in self.state.targets[i]:
                    # Find all synapses from i to j
                    synapses = np.where(self.state.targets[i] == j)[0]
                    pre.extend([(i, s) for s in synapses])
            self.state.pre_indices[j] = np.array(pre, dtype=np.int32)
            
    def _initialize_delays(self) -> None:
        """
        Initialize synaptic transmission delays
        """
        n, m = self.config.network.N, self.config.network.M
        ne = self.config.network.Ne
        d = self.config.network.D
        
        # Initialize all delays
        self.state.delays = np.ones((n, m), dtype=np.int32)
        
        # For excitatory neurons, use distance-dependent delays
        for i in range(ne):
            for j in range(m):
                target = self.state.targets[i, j]
                # Calculate "distance" based on neuron indices
                dist = min(abs(i - target), n - abs(i - target))  # Periodic boundary
                # Map distance to delay (1 to D ms)
                self.state.delays[i, j] = max(1, min(d, 1 + dist * d // n))
        
    def _initialize_weights(self) -> None:
        """
        Initialize synaptic weights with slight variability
        """
        n, m = self.config.network.N, self.config.network.M
        ne = self.config.network.Ne
        
        # Initialize excitatory weights with variability
        w_exc = self.config.synapse.W_EXC_INIT
        self.state.weights_exc[:ne] = w_exc + \
            np.random.normal(0, w_exc * 0.1, size=(ne, m))
        self.state.weights_exc[:ne] = np.clip(
            self.state.weights_exc[:ne], w_exc * 0.5, w_exc * 1.5)
            
        # Initialize inhibitory weights with variability
        w_inh = self.config.synapse.W_INH_INIT
        self.state.weights_inh[ne:] = w_inh + \
            np.random.normal(0, abs(w_inh) * 0.1, size=(n - ne, m))
        self.state.weights_inh[ne:] = np.clip(
            self.state.weights_inh[ne:], w_inh * 1.5, w_inh * 0.5)
        
    def _initialize_stdp(self) -> None:
        """
        Initialize STDP-related variables
        """
        self.state.stdp_traces = np.zeros(self.config.network.N)
        self.state.weight_changes = np.zeros((self.config.network.N, 
                                            self.config.network.M))
        
    def update_stdp_traces(self, dt: float) -> None:
        """
        Update all STDP traces with exponential decay.
        
        Args:
            dt: Time step in ms
        """
        tau = self.config.synapse.TAU_STDP
        self.state.stdp_traces *= np.exp(-dt / tau)
        
    def on_spike(self, neuron_id: int, t: float) -> None:
        """
        Handle STDP updates when a neuron spikes.
        
        Args:
            neuron_id: ID of the spiking neuron
            t: Current simulation time in ms
        """
        ne = self.config.network.Ne
        
        # Set trace for this neuron
        self.state.stdp_traces[neuron_id] += self.config.synapse.A_PLUS
        
        # If this is a postsynaptic spike
        if neuron_id < ne:  # Only for excitatory neurons
            # Look up all excitatory presynaptic partners
            for pre_id, syn_id in self.state.pre_indices[neuron_id]:
                # Get delay for this synapse
                delay = self.state.delays[pre_id, syn_id]
                
                # Add to weight change based on presynaptic trace
                self.state.weight_changes[pre_id, syn_id] += \
                    self.state.stdp_traces[pre_id] * \
                    np.exp(-delay / self.config.synapse.TAU_STDP)
                    
        # If this is a presynaptic spike
        if neuron_id < ne:  # Only for excitatory neurons
            # For all postsynaptic targets
            for syn_id, post_id in enumerate(self.state.targets[neuron_id]):
                # Subtract from weight change based on postsynaptic trace
                self.state.weight_changes[neuron_id, syn_id] -= \
                    self.config.synapse.A_MINUS * \
                    self.state.stdp_traces[post_id]
                    
    def apply_weight_changes(self) -> None:
        """
        Apply accumulated weight changes and reset.
        """
        ne = self.config.network.Ne
        
        # Add small positive drift to prevent silencing
        self.state.weight_changes[:ne] += self.config.synapse.WEIGHT_DRIFT
        
        # Apply changes to excitatory weights
        self.state.weights_exc[:ne] += self.state.weight_changes[:ne]
        
        # Clip weights to bounds
        self.state.weights_exc[:ne] = np.clip(
            self.state.weights_exc[:ne], 0, self.config.synapse.W_MAX)
            
        # Reset weight changes
        self.state.weight_changes.fill(0)
        
    def get_delayed_input(self, t: int, delay_buffer: List[List[Tuple[int, float]]]) \
            -> np.ndarray:
        """
        Get synaptic input for the current timestep from delay buffer.
        
        Args:
            t: Current time step
            delay_buffer: List of pending synaptic events per delay slot
            
        Returns:
            Array of input currents for each neuron
        """
        # Pre-allocate array if not already done
        if not hasattr(self, '_input_buffer'):
            self._input_buffer = np.zeros(self.config.network.N)
        else:
            self._input_buffer.fill(0)
            
        current_events = delay_buffer[t % self.config.network.D]
        if not current_events:
            return self._input_buffer
            
        # Process events one by one (more reliable than vectorized for sparse events)
        for target, weight in current_events:
            self._input_buffer[target] += weight
            
        return self._input_buffer
