import scipy.io
import numpy as np
import pandas as pd
import os

# Create directory for CSV files if it doesn't exist
os.makedirs('output_csv', exist_ok=True)

# Load the .mat file
mat_data = scipy.io.loadmat('handwritingBCIData/RNNTrainingSteps/Step1_TimeWarping/t5.2019.05.08_warpedCubes.mat')

# Process each letter/symbol in the dataset
for key in mat_data.keys():
    # Skip metadata keys and timing information
    if key.startswith('__') or key.endswith('_T'):
        continue
    
    # Get data and timing information
    data = mat_data[key]
    timing = mat_data[f'{key}_T']
    
    # Reshape the data for CSV format
    # For each trial, create a separate CSV file
    for trial in range(data.shape[0]):
        # Create DataFrame for this trial
        trial_data = pd.DataFrame(
            data[trial],  # Shape: (time_points, features)
            columns=[f'feature_{i+1}' for i in range(data.shape[2])]
        )
        
        # Add timing information
        trial_data['time'] = timing[:, trial]
        
        # Save to CSV
        output_file = f'output_csv/{key}_trial_{trial+1}.csv'
        trial_data.to_csv(output_file, index=False)
        print(f"Saved {output_file}")

print("\nAll data has been exported to CSV files in the 'output_csv' directory.")
print(f"Created {len([k for k in mat_data.keys() if not k.startswith('__') and not k.endswith('_T')])} sets of trial files.")

# Load the .mat file
mat_data = scipy.io.loadmat('handwritingBCIData/RNNTrainingSteps/Step1_TimeWarping/t5.2019.05.08_warpedCubes.mat')
print("Available keys in the .mat file:")
print(mat_data.keys())

# Get data for letter 'a' (both the data and timing)
data = mat_data['a']
timing = mat_data['a_T']
print("\nData shape:", data.shape)
print("Data type:", data.dtype)

# Display some statistics about the data
print("\nData statistics:")
print("Mean:", np.mean(data))
print("Standard deviation:", np.std(data))
print("Min value:", np.min(data))
print("Max value:", np.max(data))

# Display first few elements of the data
print("\nFirst few elements of the data:")
if len(data.shape) > 2:
    print("First slice of 3D/4D array:")
    print(data[0, :10, :10])  # Showing 10x10 slice of first dimension
else:
    print(data[:10, :10])  # Showing 10x10 slice for 2D array
