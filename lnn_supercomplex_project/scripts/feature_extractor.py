"""
Supercomplex Feature Extractor

This module extracts relevant features from PDB structures for energy prediction.
"""

import numpy as np
import sys
import os

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa

def extract_structural_features(pdb_file):
    """
    Extract structural features from a PDB file.
    
    Args:
        pdb_file (str): Path to PDB file
        
    Returns:
        np.ndarray: Array of structural features
    """
    # Parse PDB file
    parser = PDBParser()
    structure = parser.get_structure("supercomplex", pdb_file)
    
    # Extract features
    features = []
    
    # Process each chain in the structure
    for model in structure:
        for chain in model:
            # Extract amino acid sequence
            sequence = []
            # Extract atomic coordinates
            coords = []
            
            for residue in chain:
                if is_aa(residue):
                    # Get residue type
                    residue_name = residue.get_resname()
                    sequence.append(residue_name)
                    
                    # Get atom coordinates
                    for atom in residue:
                        coords.append(atom.get_coord())
            
            # Convert to features
            if coords:
                coords = np.array(coords)
                # Calculate centroid
                centroid = np.mean(coords, axis=0)
                # Calculate radius of gyration
                rg = np.sqrt(np.mean(np.sum((coords - centroid)**2, axis=1)))
                
                # Add features
                features.extend([centroid[0], centroid[1], centroid[2], rg])
    
    return np.array(features)

def process_pdb_directory(pdb_directory):
    """
    Process all PDB files in a directory and extract features.
    
    Args:
        pdb_directory (str): Path to directory containing PDB files
        
    Returns:
        dict: Dictionary mapping PDB IDs to feature arrays
    """
    import os
    
    features = {}
    
    for filename in os.listdir(pdb_directory):
        if filename.endswith(".pdb") or filename.endswith(".ent"):
            # Extract PDB ID from filename (remove extension)
            pdb_id = os.path.splitext(filename)[0]
            # Remove 'pdb' prefix if present (e.g., pdb6yxu.ent -> 6yxu)
            if pdb_id.startswith("pdb"):
                pdb_id = pdb_id[3:]
            pdb_file = os.path.join(pdb_directory, filename)
            
            try:
                pdb_features = extract_structural_features(pdb_file)
                features[pdb_id] = pdb_features
            except Exception as e:
                print(f"Error processing {filename}: {e}")
    
    return features