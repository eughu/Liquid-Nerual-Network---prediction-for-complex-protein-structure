"""
Data Processing Pipeline

This script processes downloaded PDB files and prepares data for LNN training.
"""

import os
import sys
import numpy as np

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.feature_extractor import process_pdb_directory

def create_processed_directory():
    """
    Create directory for processed data.
    """
    os.makedirs("data/processed", exist_ok=True)

def process_structural_data():
    """
    Process all downloaded PDB files and extract features for LNN training.
    """
    print("Processing structural data...")
    
    # Process PDB files
    pdb_directory = "data/pdb_files"
    if not os.path.exists(pdb_directory):
        print(f"Directory {pdb_directory} not found. Please download PDB files first.")
        return
    
    # Count number of PDB and ENT files
    pdb_count = len([f for f in os.listdir(pdb_directory) if f.endswith(".pdb")])
    ent_count = len([f for f in os.listdir(pdb_directory) if f.endswith(".ent")])
    print(f"Found {pdb_count} .pdb files and {ent_count} .ent files in {pdb_directory}")
    
    features = process_pdb_directory(pdb_directory)
    
    # Save processed features
    create_processed_directory()
    
    for pdb_id, pdb_features in features.items():
        feature_file = f"data/processed/{pdb_id}.npy"
        np.save(feature_file, pdb_features)
        print(f"Saved features for {pdb_id} to {feature_file}")
    
    print(f"Processed {len(features)} PDB structures.")

def main():
    """
    Main data processing function.
    """
    print("Running data processing pipeline...")
    process_structural_data()
    print("Data processing complete.")

if __name__ == "__main__":
    main()