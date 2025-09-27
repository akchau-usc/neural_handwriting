import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Load raw data which contains the spike information
raw_data = scipy.io.loadmat('handwritingBCIData/Datasets/t5.2019.05.08/singleLetters.mat')

def plot_spike_patterns(data, letter='a', trial_idx=0, time_window=(0, 50), channels=(0, 20)):
    """
    Plot spike patterns for a given letter trial
    - Raster plot showing individual channel spikes
    - Population firing rate over time
    - Channel-wise firing rate heatmap
    """
    # Get spike data for the specified letter
    spike_data = data[f'neuralActivityCube_{letter}'][trial_idx]
    
    # Create figure with grid layout
    fig = plt.figure(figsize=(15, 10))
    gs = GridSpec(2, 2, figure=fig)
    
    # 1. Spike Raster Plot
    ax1 = fig.add_subplot(gs[0, :])
    for ch_idx in range(channels[0], channels[1]):
        # Find time points where spikes occurred (threshold at mean + 2*std)
        threshold = np.mean(spike_data[:, ch_idx]) + 2 * np.std(spike_data[:, ch_idx])
        spike_times = np.where(spike_data[time_window[0]:time_window[1], ch_idx] > threshold)[0]
        if len(spike_times) > 0:
            ax1.plot(spike_times, [ch_idx] * len(spike_times), '|', color='black', markersize=4)
    
    ax1.set_title(f'Spike Raster Plot - Letter "{letter}" Trial {trial_idx+1}')
    ax1.set_xlabel('Time Points')
    ax1.set_ylabel('Channel Number')
    ax1.set_ylim(channels[0]-0.5, channels[1]-0.5)
    
    # 2. Population Firing Rate
    ax2 = fig.add_subplot(gs[1, 0])
    pop_rate = np.mean(spike_data[time_window[0]:time_window[1], channels[0]:channels[1]], axis=1)
    ax2.plot(pop_rate, 'b-', linewidth=2)
    ax2.set_title('Population Firing Rate')
    ax2.set_xlabel('Time Points')
    ax2.set_ylabel('Average Activity')
    ax2.grid(True)
    
    # 3. Channel-wise Firing Rate Heatmap
    ax3 = fig.add_subplot(gs[1, 1])
    im = ax3.imshow(spike_data[time_window[0]:time_window[1], channels[0]:channels[1]].T, 
                    aspect='auto', cmap='hot')
    ax3.set_title('Channel-wise Firing Rate')
    ax3.set_xlabel('Time Points')
    ax3.set_ylabel('Channel Number')
    plt.colorbar(im, ax=ax3, label='Spike Rate')
    
    plt.tight_layout()
    plt.savefig(f'neural_spikes_{letter}_trial_{trial_idx+1}.png')
    plt.close()

# Plot spike patterns for different letters
letters = ['a', 'b', 'c']
for letter in letters:
    plot_spike_patterns(raw_data, letter=letter, trial_idx=0)

# Create a comparison plot showing firing rate differences between letters
plt.figure(figsize=(12, 6))
for letter in letters:
    spike_data = raw_data[f'neuralActivityCube_{letter}'][0]  # first trial
    # Calculate mean firing rate across channels
    firing_rate = np.mean(spike_data[:100, :], axis=1)  # first 100 time points
    plt.plot(firing_rate, label=f'Letter {letter}', linewidth=2)

plt.title('Comparison of Firing Rates Across Letters')
plt.xlabel('Time Points')
plt.ylabel('Average Firing Rate')
plt.legend()
plt.grid(True)
plt.savefig('firing_rate_comparison.png')
plt.close()