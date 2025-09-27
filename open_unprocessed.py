import scipy.io
import numpy as np

# Load raw data files
raw_letters = scipy.io.loadmat('handwritingBCIData/Datasets/t5.2019.05.08/singleLetters.mat')
raw_sentences = scipy.io.loadmat('handwritingBCIData/Datasets/t5.2019.05.08/sentences.mat')

# Print available keys and data structures
print("Single Letters Data:")
print("-------------------")
print("Available keys:", raw_letters.keys())
for key in raw_letters.keys():
    if not key.startswith('__'):  # Skip MATLAB metadata
        print(f"\nKey: {key}")
        data = raw_letters[key]
        print(f"Type: {type(data)}")
        print(f"Shape: {data.shape}")
        print(f"Data type: {data.dtype}")
        if len(data) > 0:
            print(f"Sample non-null values: {np.any(~np.isnan(data))}")

print("\nSentences Data:")
print("--------------")
print("Available keys:", raw_sentences.keys())
for key in raw_sentences.keys():
    if not key.startswith('__'):  # Skip MATLAB metadata
        print(f"\nKey: {key}")
        data = raw_sentences[key]
        print(f"Type: {type(data)}")
        print(f"Shape: {data.shape}")
        print(f"Data type: {data.dtype}")
        if len(data) > 0:
            print(f"Sample non-null values: {np.any(~np.isnan(data))}")