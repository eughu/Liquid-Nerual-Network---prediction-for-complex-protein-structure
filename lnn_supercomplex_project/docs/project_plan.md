# Liquid Neural Network for Supercomplex Assembly Energy Prediction

This project implements a Liquid Neural Network (LNN) to predict the assembly energy of supercomplex structures. LNNs are particularly well-suited for this task due to their ability to process sequential data and capture temporal dynamics in molecular interactions.

## Project Structure

- `data/` - PDB structures and processed data
- `models/` - LNN implementations and trained models
- `scripts/` - Data processing and training scripts
- `results/` - Prediction outputs and analysis

## Implementation Plan

1. **Data Collection**:
   - Download supercomplex structures from PDB
   - Extract relevant structural features
   - Calculate or obtain assembly energies

2. **LNN Model**:
   - Implement liquid neural network architecture
   - Adapt for structural biology data
   - Train on supercomplex dataset

3. **Prediction**:
   - Predict assembly energies for supercomplexes
   - Validate against experimental data
   - Analyze results

## Key Components

### Data Processing
- PDB file parsing
- Feature extraction from structures
- Energy calculation or retrieval

### LNN Architecture
- Liquid neural network implementation
- Sequential processing of structural data
- Energy prediction output

### Training and Evaluation
- Model training pipeline
- Validation metrics
- Result visualization