import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Load both raw and processed data
raw_letters = scipy.io.loadmat('handwritingBCIData/Datasets/t5.2019.05.08/singleLetters.mat')
processed_data = scipy.io.loadmat('handwritingBCIData/RNNTrainingSteps/Step1_TimeWarping/t5.2019.05.08_warpedCubes.mat')

def plot_neural_activity_comparison(raw_data, processed_data, letter='a', trial_idx=0):
    """Plot comparison between raw and processed neural data for a single letter trial"""
    
    # Create figure with grid layout
    fig = plt.figure(figsize=(15, 10))
    gs = GridSpec(2, 2, figure=fig)
    
    # Raw data heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    raw_trial = raw_data[f'neuralActivityCube_{letter}'][trial_idx]
    im1 = ax1.imshow(raw_trial.T, aspect='auto', cmap='viridis')
    ax1.set_title(f'Raw Neural Activity - Letter "{letter}" Trial {trial_idx+1}')
    ax1.set_xlabel('Time Points')
    ax1.set_ylabel('Neural Channels')
    plt.colorbar(im1, ax=ax1, label='Activity (uint8)')

    # Processed data heatmap
    ax2 = fig.add_subplot(gs[0, 1])
    proc_trial = processed_data[letter][trial_idx]
    im2 = ax2.imshow(proc_trial.T, aspect='auto', cmap='viridis')
    ax2.set_title(f'Processed Neural Activity - Letter "{letter}" Trial {trial_idx+1}')
    ax2.set_xlabel('Time Points')
    ax2.set_ylabel('Neural Channels')
    plt.colorbar(im2, ax=ax2, label='Normalized Activity')

    # Raw data time series for subset of channels
    ax3 = fig.add_subplot(gs[1, 0])
    channels_to_plot = [0, 50, 100, 150]
    for channel in channels_to_plot:
        ax3.plot(raw_trial[:, channel], label=f'Channel {channel}')
    ax3.set_title('Raw Data - Selected Channels')
    ax3.set_xlabel('Time Points')
    ax3.set_ylabel('Activity')
    ax3.legend()

    # Processed data time series for same channels
    ax4 = fig.add_subplot(gs[1, 1])
    for channel in channels_to_plot:
        ax4.plot(proc_trial[:, channel], label=f'Channel {channel}')
    ax4.set_title('Processed Data - Selected Channels')
    ax4.set_xlabel('Time Points')
    ax4.set_ylabel('Normalized Activity')
    ax4.legend()

    plt.tight_layout()
    plt.savefig(f'neural_activity_{letter}_trial_{trial_idx+1}.png')
    plt.close()

# Plot comparisons for a few different letters
letters_to_plot = ['a', 'b', 'c']
for letter in letters_to_plot:
    plot_neural_activity_comparison(raw_letters, processed_data, letter=letter, trial_idx=0)

# Create a summary plot showing average activity across trials for different letters
fig, axes = plt.subplots(2, 2, figsize=(15, 15))
fig.suptitle('Average Neural Activity Patterns Across Letters', fontsize=16)

letters = ['a', 'b', 'c', 'd']
for idx, letter in enumerate(letters):
    row = idx // 2
    col = idx % 2
    
    # Calculate mean activity across trials
    mean_activity = np.mean(processed_data[letter], axis=0)
    
    # Plot heatmap
    im = axes[row, col].imshow(mean_activity.T, aspect='auto', cmap='viridis')
    axes[row, col].set_title(f'Letter "{letter}" - Average Activity')
    axes[row, col].set_xlabel('Time Points')
    axes[row, col].set_ylabel('Neural Channels')
    plt.colorbar(im, ax=axes[row, col])

plt.tight_layout()
plt.savefig('average_activity_comparison.png')
plt.close()

# Plot temporal evolution of activity
plt.figure(figsize=(15, 6))
letters = ['a', 'b', 'c', 'd', 'e']
for letter in letters:
    # Calculate mean activity across trials and channels
    mean_activity = np.mean(processed_data[letter], axis=(0, 2))
    plt.plot(mean_activity, label=f'Letter {letter}')

plt.title('Temporal Evolution of Neural Activity')
plt.xlabel('Time Points')
plt.ylabel('Average Normalized Activity')
plt.legend()
plt.grid(True)
plt.savefig('temporal_evolution.png')
plt.close()