from typing import List, Tuple, Set, Dict, Optional
import numpy as np
from dataclasses import dataclass
from collections import defaultdict
from tqdm import tqdm
from .config import Config
from .network import Network

@dataclass
class PolychronousGroup:
    """
    Representation of a polychronous group
    """
    members: List[int]  # Neuron IDs
    times: List[int]    # Firing times relative to group onset
    seed: Tuple[int, int, int]  # Initial triplet that generated the group
    
    @property
    def size(self) -> int:
        """
        Number of neurons in the group
        """
        return len(self.members)
    
    @property
    def time_span(self) -> int:
        """
        Duration from first to last spike in ms
        """
        return max(self.times) - min(self.times)
    
    @property
    def path_length(self) -> int:
        """
        Maximum number of synaptic hops in the group
        """
        return len(set(self.times))

class GroupFinder:
    """
    polychronous groups
    """
    
    def __init__(
            self, 
            network: Network, 
            config: Config = Config()
        ):
        self.network = network
        self.config = config
        
    def find_groups(self) -> List[PolychronousGroup]:
        """
        Find all polychronous groups in the network by analyzing excitatory neurons for convergent triplets
        
        Returns:
            List of detected groups
        """
        groups = []
        ne = self.config.network.Ne
        
        print("\nSearching for polychronous groups:")
        
        exc_weights = self.network.state.weights_exc[:ne].copy()
        exc_delays = self.network.state.delays[:ne].copy()
        exc_targets = self.network.state.targets[:ne].copy()
        
        # Create lookup for presynaptic partners
        pre_partners = {}
        for i in range(ne):
            pre_partners[i] = [(pre_id, syn_id) for pre_id, syn_id in self.network.state.pre_indices[i] if pre_id < ne]  # Only excitatory
        
        max_targets = min(100, ne)  # Limit search to 100 random targets
        sample_targets = np.random.choice(ne, size=max_targets, replace=False)
        
        pbar = tqdm(sample_targets, desc="Analyzing neurons", total=max_targets)
        for target in pbar:
            # Get excitatory presynaptic partners with strong weights
            pre = [(pre_id, syn_id) for pre_id, syn_id in pre_partners[target] if exc_weights[pre_id, syn_id] >= self.config.neuron.V_THRESH / 3]
            
            if len(pre) < 3:continue
                
            max_triplets = 50
            triplet_count = 0
            for i, (pre1, syn1) in enumerate(pre[:-2]):
                d1 = exc_delays[pre1, syn1]
                w1 = exc_weights[pre1, syn1]
                
                for j, (pre2, syn2) in enumerate(pre[i+1:-1]):
                    d2 = exc_delays[pre2, syn2]

                    # Quick delay check
                    if abs(d1 - d2) > 1:continue
                    w2 = exc_weights[pre2, syn2]

                    # Quick weight check
                    if w1 + w2 < self.config.neuron.V_THRESH * 0.6:continue
                    
                    for pre3, syn3 in pre[i+j+2:]:
                        d3 = exc_delays[pre3, syn3]

                        # Quick delay check
                        if abs(d2 - d3) > 1:continue
                        w3 = exc_weights[pre3, syn3]

                        # Final weight check
                        if w1 + w2 + w3 < self.config.neuron.V_THRESH:continue
                        
                        # here we found viable triplet, grow group
                        group = self._grow_group((pre1, pre2, pre3),(-d1, -d2, -d3))
                        
                        if group and group.size >= self.config.group.MIN_GROUP_SIZE:
                            groups.append(group)
                            pbar.set_description(
                                f"Found {len(groups)} groups | Latest size: {group.size}")
                            
                        triplet_count += 1
                        if triplet_count >= max_triplets: break
                    if triplet_count >= max_triplets: break
                if triplet_count >= max_triplets:break
        
        return self._remove_duplicates(groups)
        
    def _find_groups_in_range(
            self, 
            range_tuple: Tuple[int, int],
            target_indices: Dict[int, np.ndarray]
        ) -> List[PolychronousGroup]:
        """
        Find groups for a range of target neurons
        
        Args:
            range_tuple: (start, end) range of target neurons to analyze
            target_indices: Pre-computed target indices for each neuron
            
        Returns:
            List of groups found in this range
        """
        groups = []
        start, end = range_tuple
        
        for target in range(start, end):
            # Get excitatory presynaptic partners
            pre = self.network.state.pre_indices[target]
            if len(pre) < 3:continue
                
            # Try different triplet combinations
            for i, (pre1, syn1) in enumerate(pre[:-2]):
                for j, (pre2, syn2) in enumerate(pre[i+1:-1]):
                    for pre3, syn3 in pre[i+j+2:]:

                        # Get delays
                        d1 = self.network.state.delays[pre1, syn1]
                        d2 = self.network.state.delays[pre2, syn2]
                        d3 = self.network.state.delays[pre3, syn3]
                        
                        # Skip if delays don't allow coincidence
                        if abs(d1 - d2) > 1 or abs(d2 - d3) > 1:continue
                            
                        # Check if weights are strong enough
                        w1 = self.network.state.weights_exc[pre1, syn1]
                        w2 = self.network.state.weights_exc[pre2, syn2]
                        w3 = self.network.state.weights_exc[pre3, syn3]
                        
                        if w1 + w2 + w3 < self.config.neuron.V_THRESH:continue
                            
                        # here we found viable triplet, grow group
                        group = self._grow_group((pre1, pre2, pre3),(-d1, -d2, -d3))
                        
                        if group and group.size >= self.config.group.MIN_GROUP_SIZE:
                            groups.append(group)
                            
        return groups
    
    def _grow_group(
            self, seed: Tuple[int, int, int],
            times: Tuple[int, int, int]
        ) -> Optional[PolychronousGroup]:
        """
        Grow a group from a seed triplet
        
        Args:
            seed: Triplet of presynaptic neuron IDs
            times: Initial firing times relative to coincidence
            
        Returns:
            PolychronousGroup if successful, None otherwise
        """
        members = list(seed)
        firing_times = list(times)
        
        activated = {(n, t) for n, t in zip(members, firing_times)}
        frontier = list(activated)
        
        ne = self.config.network.Ne
        targets = self.network.state.targets[:ne]
        delays = self.network.state.delays[:ne]
        weights = self.network.state.weights_exc[:ne]
        v_thresh = self.config.neuron.V_THRESH
        
        time_windows = defaultdict(list)
        for n, t in activated:
            time_windows[t].append(n)
        
        while frontier and len(members) < 20:  # Reduced size limit
            next_frontier = []
            
            for pre, t_pre in frontier:
                
                # Get all targets and their delays
                for syn_id, post in enumerate(targets[pre]):
                    if post >= ne: continue  # Skip inhibitory
                        
                    delay = delays[pre, syn_id]
                    t_post = t_pre + delay
                    
                    # Skip if already activated
                    if (post, t_post) in activated: continue
                    
                    # Check for any neurons firing in the right window
                    coincident_spikes = []
                    total_weight = 0
                    
                    # Check time windows around t_post
                    for t in range(t_post - 1, t_post + 2):
                        for n in time_windows.get(t, []):
                            if n != pre:  # Don't count self
                                syn_indices = np.where(targets[n] == post)[0]
                                if len(syn_indices) > 0:
                                    w = weights[n, syn_indices[0]]
                                    coincident_spikes.append(n)
                                    total_weight += w
                                    if len(coincident_spikes) >= 2 and total_weight >= v_thresh: break
                        if len(coincident_spikes) >= 2 and total_weight >= v_thresh: break
                    
                    if len(coincident_spikes) >= 2 and total_weight >= v_thresh:
                        if post not in members:
                            members.append(post)
                            firing_times.append(t_post)
                            activated.add((post, t_post))
                            next_frontier.append((post, t_post))
                            time_windows[t_post].append(post)
                            firing_times.append(t_post)
                        
                        # Add to frontier
                        next_frontier.append((post, t_post))
                        activated.add((post, t_post))
            
            frontier = next_frontier
            
        if len(members) >= self.config.group.MIN_GROUP_SIZE:
            return PolychronousGroup(
                members=members,
                times=firing_times,
                seed=seed
            )
        return None
    
    def _find_coincident_inputs(
            self, 
            target: int, 
            t: int,
            activated: Set[Tuple[int, int]]
        ) -> List[Tuple[int, int]]:
        """Finds coincident inputs to a target neuron.
        
        Args:
            target: Target neuron ID
            t: Target time
            activated: Set of (neuron, time) pairs that are already active
            
        Returns:
            List of (pre_id, synapse_id) pairs with coincident arrival
        """
        coincident = []
        
        # Check all presynaptic partners
        for pre_id, syn_id in self.network.state.pre_indices[target]:
            delay = self.network.state.delays[pre_id, syn_id]
            t_pre = t - delay
            
            # Check if presynaptic neuron fires at the right time
            if (pre_id, t_pre) in activated:
                coincident.append((pre_id, syn_id))
                
        return coincident
    
    def _remove_duplicates(
            self, 
            groups: List[PolychronousGroup]
        ) -> List[PolychronousGroup]:
        """Remove duplicate groups based on member overlap.
        
        Args:
            groups: List of candidate groups
            
        Returns:
            Deduplicated list of groups
        """
        unique = []
        seen = set()
        
        for group in groups:
            # Create signature from sorted members and times
            sig = tuple(sorted(zip(group.members, group.times)))
            
            if sig not in seen:
                unique.append(group)
                seen.add(sig)
                
        return unique
    
    def find_activations(
            self, 
            spikes: List[Tuple[int, int]],
            group: PolychronousGroup,
            jitter: Optional[float] = None,
            show_progress: bool = True
        ) -> List[int]:
        """Find times when a group activates in recorded spikes.
        
        Args:
            spikes: List of (time, neuron_id) tuples
            group: Group to look for
            jitter: Maximum allowed timing jitter in ms
            show_progress: Whether to show progress bar
            
        Returns:
            List of activation onset times
        """
        if jitter is None:
            jitter = self.config.group.JITTER
            
        if not spikes: return []
            
        # Create lookup of spike times per neuron
        spike_times = defaultdict(list)
        for t, nid in spikes:
            spike_times[nid].append(t)
            
        # Find potential activation times
        activations = []
        min_time = min(group.times)
        
        # Get spikes from the first member
        first_member = group.members[0]
        if first_member not in spike_times: return []
            
        # Count excitatory members for ratio calculation
        exc_members = len([n for n in group.members if n < self.config.network.Ne])
        if exc_members == 0: return []
            
        # For each spike of the first member
        spike_iter = spike_times[first_member]
        if show_progress:
            print(f"\nSearching for activations of group (size: {group.size}):")
            spike_iter = tqdm(spike_iter, desc="Analyzing spike patterns")
            
        for t in spike_iter:
            t_ref = t - min_time  # Reference time for group start
            matches = 0
            
            # Check each member's firing
            for n, t_expected in zip(group.members, group.times):
                if n >= self.config.network.Ne: continue  # Skip inhibitory
                    
                # Look for matching spike within jitter window
                t_target = t_ref + t_expected
                found = False
                
                # Binary search for closest spike
                member_spikes = spike_times.get(n, [])
                if member_spikes:
                    idx = np.searchsorted(member_spikes, t_target)
                    for i in range(max(0, idx-1), min(len(member_spikes), idx+2)):
                        if abs(member_spikes[i] - t_target) <= jitter:
                            found = True
                            break
                            
                if found:
                    matches += 1
                    
            # Check if enough members participated
            if matches / exc_members >= self.config.group.MIN_ACTIVATION_RATIO:
                activations.append(t)
                
        return sorted(activations)
