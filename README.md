# Izhikevich Polychronous Network Implementation

**Author:** Hadi Azarabad

This project implements a spiking neural network model based on Izhikevich's paper "Polychronization: Computation with Spikes" (2006). The implementation explores how spike-timing-dependent plasticity (STDP) and axonal conduction delays lead to the emergence of polychronous groups.

## Implementation Journey and Findings

### Initial Parameters (Paper-based)
I initially started with the parameters directly from the paper:
- Initial weights: E = 6.0, I = -5.0
- STDP: A+ = 0.1, A- = 0.12
- Background input: 1Hz per neuron
- Thalamic weight: 20.0

However, with these parameters, I observed very low network activity (~0.1 Hz) and no significant group formation. This led me to modify the parameters for our specific implementation.

### Modified Parameters
To achieve better network dynamics, I adjusted the parameters:
- Initial weights: E = 8.0, I = -4.0 (stronger excitation, weaker inhibition)
- STDP: A+ = 0.12, A- = 0.11 (favoring potentiation)
- Background input: 8Hz per neuron (increased drive)
- Thalamic weight: 30.0 (stronger input)

### Results Analysis

#### Network Activity
- Average excitatory firing rate: 0.2 Hz
- Average inhibitory firing rate: 0.2 Hz
- Mean excitatory weight: 8.30

While these rates are still lower than the target 2-7 Hz range, they represent a significant improvement over the initial parameters and allowed for group formation.

#### Polychronous Groups
- Total groups found: 64
- Average group size: 3.0 neurons
- Average time span: 0.1 ms
- Largest group: 3 neurons

The groups I found are minimal triplets, suggesting that our network has developed basic polychronous structures but may need longer training or further parameter tuning for more complex groups.

#### Group Activations
- Groups with activations: 10/10 analyzed
- Total activations found: 101,994
- Surrogate activations: 0

The high number of activations compared to zero surrogate activations suggests our groups are capturing real temporal patterns in the network, though the detection criteria might be too permissive.

### Visualization Results

![Raster Plot](results/raster.png)
*Spike raster showing network activity and group activations*

![Weight Distribution](results/weights.png)
*Synaptic weight distribution before and after training*

![Delay Distribution](results/delays.png)
*Distribution of synaptic delays*

![Group Statistics](results/groups.png)
*Statistics of detected polychronous groups*

![Activation Comparison](results/activations.png)
*Comparison of group activations in real vs surrogate data*

## Technical Implementation

### Key Features
- Event-driven spike delivery using delay buffers
- Efficient group detection algorithm
- Comprehensive visualization suite
- Parallel processing capabilities

## Requirements
- Python 3.12+
- Dependencies listed in `requirements.txt`

## Usage
```bash
pip install -r requirements.txt
python test.py
```

## Future Improvements
1. Investigate parameters for higher firing rates (2-7 Hz target)
2. Optimize group detection for larger groups
3. Implement more sophisticated activation detection
4. Add real-time visualization capabilities
5. Explore different network topologies

## References
1. Izhikevich, E. M. (2006). Polychronization: Computation with Spikes. Neural Computation, 18(2), 245-282.
2. Izhikevich, E. M. (2003). Simple Model of Spiking Neurons. IEEE Transactions on Neural Networks.

## License
This project is licensed under the MIT License - see the LICENSE file for details.