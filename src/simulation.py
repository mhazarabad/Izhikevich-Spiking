from typing import List, Tuple, Optional, Dict
import numpy as np
from tqdm import tqdm
from .config import Config
from .neuron import IzhikevichNetwork
from .network import Network

class Simulation:
    def __init__(self, config: Config = Config()):
        self.config = config
        np.random.seed(config.simulation.SEED)
        
        self.neurons = IzhikevichNetwork(config)
        self.network = Network(config)
        
        self.time = 0  # Current simulation time in ms
        self.delay_buffer = [[] for _ in range(config.network.D)]
        self.spike_log: List[Tuple[int, int]] = []  # (time, neuron_id)
        
    def _generate_background_input(self) -> np.ndarray:
        """
        Generate random background input currents.
        
        Returns:
            Array of input currents for each neuron
        """
        n = self.config.network.N
        rate = self.config.simulation.THALAMIC_RATE
        weight = self.config.simulation.THALAMIC_WEIGHT
        
        # Poisson process for each neuron
        spikes = np.random.rand(n) < rate * self.config.simulation.DT / 1000
        return weight * spikes
        
    def _handle_spikes(self, fired: List[int]) -> None:
        """
        Process spikes and update delay buffer.
        
        Args:
            fired: List of neurons that spiked
        """
        if not fired:
            return
            
        # Log spikes
        for nid in fired:
            self.spike_log.append((self.time, nid))
            
        # Update STDP traces
        for nid in fired:
            self.network.on_spike(nid, self.time)
            
            # Schedule synaptic events
            for syn_id, target in enumerate(self.network.state.targets[nid]):
                delay = self.network.state.delays[nid, syn_id]
                delivery_time = (self.time + delay) % self.config.network.D
                
                # Get appropriate weight based on neuron type
                if nid < self.config.network.Ne:
                    weight = self.network.state.weights_exc[nid, syn_id]
                else:
                    weight = self.network.state.weights_inh[nid, syn_id]
                    
                self.delay_buffer[delivery_time].append((target, weight))
                
    def run_training(self, duration: Optional[int] = None) -> None:
        """
        Run network simulation with plasticity. 
        
        Args:
            duration: Simulation duration in ms (default: from config)
        """
        if duration is None:
            duration = self.config.simulation.T_TRAIN
            
        dt = self.config.simulation.DT
        update_interval = self.config.synapse.UPDATE_INTERVAL
        
        # Pre-allocate arrays for efficiency
        if not hasattr(self, '_input_buffer'):
            self._input_buffer = np.zeros(self.config.network.N)
        
        # Main simulation loop with progress updates
        progress_bar = tqdm(range(0, duration, 1))
        last_update = 0
        update_interval = duration // 20  # Update stats every 5%
        
        print("\nStarting training simulation:")
        print("- Target duration: {:.1f} minutes".format(duration / 1000 / 60))
        
        recent_spikes = []  # Cache for rate calculation
        
        for t in progress_bar:
            self.time = t
            
            # Clear current delay buffer slot early
            self.delay_buffer[t % self.config.network.D] = []
            
            # Get background and synaptic input (reuse buffer)
            self._input_buffer.fill(0)
            I_bg = self._generate_background_input()
            I_syn = self.network.get_delayed_input(t, self.delay_buffer)
            np.add(I_bg, I_syn, out=self._input_buffer)
            
            # Two half-steps for numerical stability
            for _ in range(2):
                _, fired = self.neurons.step(self._input_buffer, dt/2)
                if fired:  # Only process if there are spikes
                    self._handle_spikes(fired)
                    recent_spikes.extend((t, nid) for nid in fired)
            
            # Update STDP traces less frequently
            if t % 10 == 0:  # Update every 10ms instead of every 1ms
                self.network.update_stdp_traces(dt * 10)
            
            # Update progress and apply weight changes
            if t - last_update >= update_interval:
                last_update = t
                
                # Calculate statistics from cached spikes
                window_start = t - 1000
                recent_spikes = [(tt, nid) for tt, nid in recent_spikes if tt > window_start]
                exc_rate, inh_rate = self.neurons.get_rates(recent_spikes, 1000)
                weight_stats = self.get_weight_stats()
                
                # Update progress bar
                progress_bar.set_description(
                    f"Time: {t/1000:.1f}s ({(t/duration)*100:.1f}%) | "
                    f"E-rate: {exc_rate:.1f}Hz | "
                    f"I-rate: {inh_rate:.1f}Hz | "
                    f"Mean weight: {weight_stats['exc_mean']:.2f}"
                )
                
                # Apply accumulated weight changes
                self.network.apply_weight_changes()
                
    def run_testing(
            self, 
            duration: Optional[int] = None,
            stimulus: Optional[List[Tuple[int, List[int]]]] = None
        ) -> None:
        """
        Run network simulation without plasticity.
        
        Args:
            duration: Simulation duration in ms (default: from config)
            stimulus: List of (time, [neuron_ids]) tuples for external stimulation
        """
        if duration is None:
            duration = self.config.simulation.T_TEST
            
        dt = self.config.simulation.DT
        stim_times = {t: nids for t, nids in stimulus} if stimulus else {}
        
        # Main simulation loop
        for t in tqdm(range(0, duration, 1)):
            self.time = t
            
            # Get background and synaptic input
            I_bg = self._generate_background_input()
            I_syn = self.network.get_delayed_input(t, self.delay_buffer)
            I_total = I_bg + I_syn
            
            # Add stimulus if scheduled
            if t in stim_times:
                I_total[stim_times[t]] += self.config.simulation.THALAMIC_WEIGHT
            
            # Clear current delay buffer slot
            self.delay_buffer[t % self.config.network.D] = []
            
            # Two half-steps for numerical stability
            for _ in range(2):
                _, fired = self.neurons.step(I_total, dt/2)
                self._handle_spikes(fired)
                
    def get_spike_data(
            self, 
            t_start: Optional[int] = None,
            t_end: Optional[int] = None
        ) -> List[Tuple[int, int]]:
        """
        Get spike data within a time window.
        
        Args:
            t_start: Start time in ms
            t_end: End time in ms
            
        Returns:
            List of (time, neuron_id) tuples
        """
        if t_start is None:
            t_start = 0
        if t_end is None:
            t_end = self.time
            
        return [(t, n) for t, n in self.spike_log if t_start <= t < t_end]
        
    def get_weight_stats(self) -> Dict[str, float]:
        """
        Get statistics about synaptic weights.
        
        Returns:
            Dictionary with weight statistics
        """
        exc_weights = self.network.state.weights_exc[:self.config.network.Ne]
        inh_weights = self.network.state.weights_inh[self.config.network.Ne:]
        
        return {
            'exc_mean': np.mean(exc_weights),
            'exc_std': np.std(exc_weights),
            'inh_mean': np.mean(inh_weights),
            'inh_std': np.std(inh_weights)
        }
