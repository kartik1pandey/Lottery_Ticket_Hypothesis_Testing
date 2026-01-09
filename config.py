"""
Configuration for Early Ticket Hypothesis experiments
Phase-1: Testing existence of early sparse subnetworks
"""

import torch

class Config:
    # Dataset & Model
    DATASET = "CIFAR-100"
    MODEL = "ResNet-18"
    NUM_CLASSES = 100
    
    # Training Setup (Non-negotiable from research plan)
    OPTIMIZER = "SGD"
    MOMENTUM = 0.9
    LR = 0.1
    LR_SCHEDULE = "cosine"
    EPOCHS = 200
    BATCH_SIZE = 128
    WEIGHT_DECAY = 5e-4
    
    # Early Checkpoints (% of total training steps)
    CHECKPOINT_PERCENTAGES = [1, 3, 5]
    
    # Sparsity Levels
    SPARSITY_LEVELS = [0.5, 0.8, 0.9]  # 50%, 80%, 90%
    
    # Mask Generation Methods
    MASK_METHODS = ["random", "magnitude", "snip"]
    
    # Training Regimes
    REGIMES = ["inherit", "reinit"]
    
    # Experiment Matrix: 3 checkpoints × 3 sparsities × 3 masks × 2 regimes = 54 runs
    
    # Pass/Fail Criteria
    EARLY_TICKET_THRESHOLD = 0.95  # 95% of dense accuracy
    INHERITANCE_GAP_THRESHOLD = 0.05  # 5% minimum gap
    CORRELATION_THRESHOLD = 0.5  # Spearman correlation
    SPARSITY_TOLERANCE = 0.03  # 3% accuracy drop at 80% sparsity
    
    # Hardware
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 4
    
    # Logging
    LOG_INTERVAL = 100
    SAVE_DIR = "experiments"
    
    # Seeds for reproducibility
    SEEDS = [42, 123, 456]