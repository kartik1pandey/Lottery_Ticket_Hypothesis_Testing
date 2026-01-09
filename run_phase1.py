"""
Quick start script for Phase-1 Early Ticket Hypothesis experiments
"""

import torch
import numpy as np
from experiment_runner import ExperimentRunner
from config import Config

def main():
    """Run Phase-1 experiments with proper setup"""
    print("🎯 Early Ticket Hypothesis - Phase 1 Experiments")
    print("="*60)
    
    # Set random seeds for reproducibility
    torch.manual_seed(Config.SEEDS[0])
    np.random.seed(Config.SEEDS[0])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(Config.SEEDS[0])
    
    # Create config and runner
    config = Config()
    runner = ExperimentRunner(config)
    
    print(f"Configuration:")
    print(f"  Dataset: {config.DATASET}")
    print(f"  Model: {config.MODEL}")
    print(f"  Device: {config.DEVICE}")
    print(f"  Epochs: {config.EPOCHS}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    
    # Calculate experiment scope
    total_experiments = (len(config.CHECKPOINT_PERCENTAGES) * 
                        len(config.SPARSITY_LEVELS) * 
                        len(config.MASK_METHODS) * 
                        len(config.REGIMES)) + 1
    
    print(f"\nExperiment Matrix:")
    print(f"  Checkpoints: {config.CHECKPOINT_PERCENTAGES}%")
    print(f"  Sparsity levels: {[int(s*100) for s in config.SPARSITY_LEVELS]}%")
    print(f"  Mask methods: {config.MASK_METHODS}")
    print(f"  Regimes: {config.REGIMES}")
    print(f"  Total experiments: {total_experiments}")
    
    # Confirm before starting
    response = input(f"\nProceed with {total_experiments} experiments? (y/N): ")
    if response.lower() != 'y':
        print("Experiment cancelled.")
        return
    
    try:
        # Run experiments
        results, analysis = runner.run_full_experiment()
        
        print("\n🎉 Phase-1 experiments completed!")
        print(f"Results saved to: {runner.exp_dir}")
        
        # Show key results
        decision = analysis['phase1_decision']
        print(f"\n📊 Phase-1 Decision: {decision['recommendation']}")
        print(f"Criteria met: {decision['criteria_met']}/4")
        
        if decision['proceed_to_phase2']:
            print("\n✅ Early tickets exist! GA search is justified.")
            print("Next step: Implement Phase-2 genetic algorithm.")
        else:
            print("\n❌ Early tickets do not exist reliably.")
            print("Consider different models/datasets or stop project.")
            
    except KeyboardInterrupt:
        print("\n\nExperiment interrupted by user.")
        print("Partial results may be saved in the experiment directory.")
    except Exception as e:
        print(f"\n❌ Error during experiments: {e}")
        print("Check the logs and experiment directory for details.")

if __name__ == "__main__":
    main()