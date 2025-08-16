from typing import Tuple, List
import numpy as np
from dataclasses import dataclass

from .config import Config

@dataclass
class NeuronState:
    """
    State variables for a population of Izhikevich neurons.
    """
    v: np.ndarray  # Membrane potential
    u: np.ndarray  # Recovery variable
    type_mask: np.ndarray  # Boolean mask: True for excitatory neurons
    
    @property
    def n_neurons(self) -> int:
        """
        Total number of neurons.
        """
        return len(self.v)
    
    @property
    def n_excitatory(self) -> int:
        """
        Number of excitatory neurons.
        """
        return np.sum(self.type_mask)
    
    @property
    def n_inhibitory(self) -> int:
        """
        Number of inhibitory neurons.
        """
        return len(self.v) - np.sum(self.type_mask)

class IzhikevichNetwork:
    """
    Population of Izhikevich neurons with state management.
    """
    
    def __init__(self, config: Config = Config()):
        self.config = config
        self._initialize_state()
        
    def _initialize_state(self) -> None:
        """
        Initialize membrane potentials and recovery variables.
        """
        n = self.config.network.N
        ne = self.config.network.Ne
        
        # Create neuron type mask (True for excitatory)
        type_mask = np.zeros(n, dtype=bool)
        type_mask[:ne] = True
        
        # Initialize state variables
        v = np.full(n, self.config.neuron.V_INIT)
        u = np.full(n, self.config.neuron.U_INIT)
        
        self.state = NeuronState(v=v, u=u, type_mask=type_mask)
        
    def step(self, I: np.ndarray, dt: float) -> Tuple[np.ndarray, List[int]]:
        """
        Advance neurons one timestep using the Izhikevich update equations.
        
        Args:
            I: Input currents for each neuron
            dt: Time step size in ms
            
        Returns:
            Tuple of (membrane potentials, list of neurons that spiked)
        """
        # Cache neuron parameters for performance
        if not hasattr(self, '_cached_params'):
            # Pre-compute neuron parameters once
            self._cached_params = {
                'a': np.where(self.state.type_mask, 
                           self.config.neuron.RS_PARAMS[0],
                           self.config.neuron.FS_PARAMS[0]),
                'b': np.where(self.state.type_mask,
                           self.config.neuron.RS_PARAMS[1], 
                           self.config.neuron.FS_PARAMS[1]),
                'c': np.where(self.state.type_mask,
                           self.config.neuron.RS_PARAMS[2],
                           self.config.neuron.FS_PARAMS[2]),
                'd': np.where(self.state.type_mask,
                           self.config.neuron.RS_PARAMS[3],
                           self.config.neuron.FS_PARAMS[3])
            }
        
        # Use cached parameters
        a = self._cached_params['a']
        b = self._cached_params['b']
        c = self._cached_params['c']
        d = self._cached_params['d']
        
        # Update membrane potential v and recovery variable u using Izhikevich equations
        # dv/dt = 0.04v² + 5v + 140 - u + I
        # du/dt = a(bv - u)
        self.state.v += dt * (0.04 * self.state.v**2 + 5 * self.state.v + 140 - self.state.u + I)
        self.state.u += dt * (a * (b * self.state.v - self.state.u))
        
        # Numerical stability: clamp membrane potential to avoid extreme values
        self.state.v = np.clip(self.state.v, -100, self.config.neuron.V_THRESH)
        
        # Find neurons that spiked
        fired = np.where(self.state.v >= self.config.neuron.V_THRESH)[0]
        
        # Reset membrane potential and update recovery variable for spiked neurons
        if len(fired) > 0:
            self.state.v[fired] = c[fired]
            self.state.u[fired] = self.state.u[fired] + d[fired]
            
        return self.state.v, fired.tolist()
    
    def get_rates(self, spikes: List[Tuple[int, int]], window: int) -> Tuple[float, float]:
        """
        Calculate firing rates for excitatory and inhibitory populations.
        
        Args:
            spikes: List of (time, neuron_id) tuples
            window: Time window in ms for rate calculation
            
        Returns:
            Tuple of (excitatory_rate, inhibitory_rate) in Hz
        """
        if not spikes:
            return 0.0, 0.0
            
        spike_times = np.array([t for t, _ in spikes])
        spike_ids = np.array([n for _, n in spikes])
        
        # Count spikes in excitatory and inhibitory populations
        exc_mask = self.state.type_mask[spike_ids]
        n_exc = np.sum(exc_mask)
        n_inh = len(spike_ids) - n_exc
        
        # Convert to rates in Hz
        exc_rate = n_exc * 1000 / (window * self.state.n_excitatory)
        inh_rate = n_inh * 1000 / (window * self.state.n_inhibitory)
        
        return exc_rate, inh_rate
