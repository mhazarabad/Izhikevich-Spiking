import os
import numpy as np
from src.config import Config
from src.simulation import Simulation
from src.group_finder import GroupFinder
from src.visualization import Visualizer

RESULTS_DIR = 'results'

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    config = Config()
    sim = Simulation(config)
    viz = Visualizer(config)
    
    print("Starting training phase...")
    sim.run_training()
    
    # Save training results
    weights_before = sim.network.state.weights_exc.copy()
    spikes_train = sim.get_spike_data(t_start=-30000)  # Last 30 seconds
    
    # Find and analyze groups
    finder = GroupFinder(sim.network, config)
    groups = finder.find_groups()
    
    print(f"\nGroup Analysis Results:")
    print(f"- Total groups found: {len(groups)}")
    
    if groups:
        print(f"- Average group size: {sum(g.size for g in groups) / len(groups):.1f} neurons")
        print(f"- Average time span: {sum(g.time_span for g in groups) / len(groups):.1f} ms")
        print(f"- Largest group: {max(g.size for g in groups)} neurons")
    else:
        print("No groups were found. This might indicate:")
        print("  * Network needs more training time")
        print("  * STDP parameters might need adjustment")
        print("  * Connectivity or delay parameters might need tuning")
    
    print("Running test phase...")
    sim.run_testing()
    spikes_test = sim.get_spike_data()
    
    print("\nAnalyzing group activations...")
    # Find group activations
    group_acts = {}
    real_acts = []
    surrogate_acts = []
    
    # Generate surrogate data by time-reversing spikes
    rev_spikes = [(sim.config.simulation.T_TEST - t, n) for t, n in spikes_test]
    
    # Analyze first 10 groups or all if fewer
    analyze_groups = groups[:min(10, len(groups))]
    for i, group in enumerate(analyze_groups):
        # Find activations in real data
        acts = finder.find_activations(spikes_test, group, show_progress=False)
        if acts:
            group_acts[i] = acts
            real_acts.extend(acts)
            
        # Find activations in surrogate data
        surr_acts = finder.find_activations(rev_spikes, group, show_progress=False)
        surrogate_acts.extend(surr_acts)
    
    print(f"\nActivation Analysis:")
    print(f"- Groups with activations: {len(group_acts)}/{len(analyze_groups)}")
    print(f"- Total activations found: {len(real_acts)}")
    print(f"- Surrogate activations: {len(surrogate_acts)}")
    
    print("\nGenerating plots...")
    # Generate visualizations
    viz.plot_raster(
        spikes_test, 0, 10000, group_acts,
        save_path=f'{RESULTS_DIR}/raster.png'
    )
    
    viz.plot_weight_distribution(
        weights_before,
        sim.network.state.weights_exc,
        save_path=f'{RESULTS_DIR}/weights.png'
    )
    
    viz.plot_delay_distribution(
        sim.network.state.delays,
        save_path=f'{RESULTS_DIR}/delays.png'
    )
    
    viz.plot_group_statistics(
        groups,
        save_path=f'{RESULTS_DIR}/groups.png'
    )
    
    viz.plot_activation_comparison(
        real_acts, surrogate_acts,
        save_path=f'{RESULTS_DIR}/activations.png'
    )
    
    print(f"Done! Results saved in '{RESULTS_DIR}' directory")

if __name__ == '__main__':
    main()
