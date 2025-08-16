from typing import List, Tuple, Optional, Dict
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from .config import Config
from .group_finder import PolychronousGroup

class Visualizer:    
    def __init__(self, config: Config = Config()):
        self.config = config
        plt.style.use('default')
        
    def plot_raster(
            self, 
            spikes: List[Tuple[int, int]], 
            t_start: int,
            t_end: int, 
            group_acts: Optional[Dict[int, List[int]]] = None,
            save_path: Optional[str] = None
        ) -> None:
        """
        Plot spike raster with optional group activations.
        
        Args:
            spikes: List of (time, neuron_id) tuples
            t_start: Start time for plot window
            t_end: End time for plot window
            group_acts: Dict mapping group ID to activation times
            save_path: Path to save figure (if None, display)
        """
        # Filter spikes in time window
        times = []
        neurons = []
        
        for t, n in spikes:
            if t_start <= t < t_end:
                times.append(t)
                neurons.append(n)
                
        # Create figure
        plt.figure(figsize=(12, 6))
        
        # Plot spikes
        plt.plot(times, neurons, 'k.', markersize=1, alpha=0.5)
        
        # Add group activation bands if provided
        if group_acts:
            colors = plt.cm.rainbow(np.linspace(0, 1, len(group_acts)))
            
            for (_, acts), color in zip(group_acts.items(), colors):
                for t in acts:
                    if t_start <= t < t_end:
                        plt.axvline(t, color=color, alpha=0.2)
                        
        # Customize plot
        plt.xlabel('Time (ms)')
        plt.ylabel('Neuron ID')
        plt.title('Spike Raster Plot')
        
        # Add line at excitatory/inhibitory boundary
        plt.axhline(self.config.network.Ne, color='r', linestyle='--', alpha=0.5)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
            
    def plot_weight_distribution(
            self, 
            weights_before: np.ndarray,
            weights_after: np.ndarray,
            save_path: Optional[str] = None
        ) -> None:
        """
        Plot weight distribution before and after training.
        
        Args:
            weights_before: Initial weight matrix
            weights_after: Final weight matrix
            save_path: Path to save figure
        """
        plt.figure(figsize=(10, 5))
        
        plt.subplot(121)
        plt.hist(
            weights_before.flatten(), 
            bins=50, density=True,
            alpha=0.7, label='Initial'
        )
        plt.xlabel('Synaptic Weight')
        plt.ylabel('Density')
        plt.title('Initial Weight Distribution')
        
        plt.subplot(122)
        plt.hist(
            weights_after.flatten(), bins=50, 
            density=True,
            alpha=0.7, label='Final'
        )
        plt.xlabel('Synaptic Weight')
        plt.ylabel('Density')
        plt.title('Final Weight Distribution')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
            
    def plot_delay_distribution(
            self, 
            delays: np.ndarray,
            save_path: Optional[str] = None
        ) -> None:
        """
        Plot distribution of synaptic delays.
        
        Args:
            delays: Delay matrix
            save_path: Path to save figure
        """
        ne = self.config.network.Ne
        
        plt.figure(figsize=(10, 5))
        
        # Excitatory delays
        plt.subplot(121)
        plt.hist(delays[:ne].flatten(), bins=range(1, self.config.network.D + 2),
                density=True, alpha=0.7, label='Excitatory')
        plt.xlabel('Delay (ms)')
        plt.ylabel('Density')
        plt.title('Excitatory Delay Distribution')
        
        # Inhibitory delays
        plt.subplot(122)
        plt.hist(
            delays[ne:].flatten(), bins=range(1, 3),
            density=True, alpha=0.7, label='Inhibitory'
        )
        plt.xlabel('Delay (ms)')
        plt.ylabel('Density')
        plt.title('Inhibitory Delay Distribution')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
            
    def plot_group_statistics(
            self, 
            groups: List[PolychronousGroup],
            save_path: Optional[str] = None
        ) -> None:
        """
        Plot statistics about detected groups.
        
        Args:
            groups: List of polychronous groups
            save_path: Path to save figure
        """
        sizes = [g.size for g in groups]
        spans = [g.time_span for g in groups]
        paths = [g.path_length for g in groups]
        
        plt.figure(figsize=(15, 5))
        
        plt.subplot(131)
        plt.hist(sizes, bins=30, density=True)
        plt.xlabel('Group Size')
        plt.ylabel('Density')
        plt.title('Group Size Distribution')
        
        plt.subplot(132)
        plt.hist(spans, bins=30, density=True)
        plt.xlabel('Time Span (ms)')
        plt.ylabel('Density')
        plt.title('Group Time Span Distribution')
        
        plt.subplot(133)
        plt.hist(paths, bins=30, density=True)
        plt.xlabel('Path Length')
        plt.ylabel('Density')
        plt.title('Group Path Length Distribution')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
            
    def plot_activation_comparison(
            self, 
            real_acts: List[int],
            surrogate_acts: List[int],
            save_path: Optional[str] = None
        ) -> None:
        """
        Plot activation frequency comparison with surrogate data.
        
        Args:
            real_acts: Activation times in real data
            surrogate_acts: Activation times in surrogate data
            save_path: Path to save figure
        """
        plt.figure(figsize=(8, 6))
        
        # Calculate activation frequencies (per minute)
        if real_acts:
            real_freq = len(real_acts) / (max(real_acts) - min(real_acts)) * 60000
        else:
            real_freq = 0
            
        if surrogate_acts:
            surr_freq = len(surrogate_acts) / \
                       (max(surrogate_acts) - min(surrogate_acts)) * 60000
        else:
            surr_freq = 0
                    
        plt.bar(
            ['Real Data', 'Surrogate'],
            [real_freq, surr_freq],
            alpha=0.7
        )
        plt.ylabel('Activations per Minute')
        plt.title('Group Activation Frequency Comparison')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
