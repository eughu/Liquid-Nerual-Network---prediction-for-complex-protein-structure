# LNN Supercomplex Project - Setup Instructions

This document provides instructions for setting up and running the LNN Supercomplex project.

## Prerequisites

- Python 3.7 or higher
- Pip package manager

## Installation

1. Install required packages:
   ```
   pip install -r requirements.txt
   ```

## Running the Project

The project can be run in two ways:

### Option 1: Run the complete pipeline
```
python run_pipeline.py
```

### Option 2: Run individual steps

1. Download PDB files:
   ```
   python scripts/download_pdb.py
   ```

2. Process structural data:
   ```
   python scripts/process_data.py
   ```

3. Train LNN model:
   ```
   python scripts/train_model.py
   ```

## Project Structure

- `data/` - Contains PDB structures and processed data
- `models/` - LNN implementations and trained models
- `scripts/` - Data processing and training scripts
- `results/` - Output predictions and analysis
- `docs/` - Documentation and project plans

## Components

1. **Data Collection**:
   - Downloads supercomplex structures from PDB
   - Extracts relevant structural features
   - Calculates or obtains assembly energies

2. **LNN Model**:
   - Implements liquid neural network architecture
   - Adapts for structural biology data
   - Trains on supercomplex dataset

3. **Prediction**:
   - Predicts assembly energies for supercomplexes
   - Validates against experimental data
   - Analyzes results