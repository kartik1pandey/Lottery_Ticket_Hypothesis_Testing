"""
Main experiment runner for Phase-1 Early Ticket Hypothesis testing
Coordinates all experiments and collects results
"""

import torch
import os
import json
import pickle
from datetime import datetime
from typing import Dict, List
import numpy as np

from config import Config
from models import ResNet18
from data_loader import get_cifar100_loaders
from trainer import Trainer
from pruning import get_mask_method, reinitialize_weights
from analysis import ExperimentAnalyzer

class ExperimentRunner:
    def __init__(self, config: Config):
        self.config = config
        self.device = config.DEVICE
        
        # Create experiment directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.exp_dir = os.path.join(config.SAVE_DIR, f"phase1_{timestamp}")
        os.makedirs(self.exp_dir, exist_ok=True)
        
        # Load data
        self.train_loader, self.test_loader = get_cifar100_loaders(
            batch_size=config.BATCH_SIZE,
            num_workers=config.NUM_WORKERS
        )
        
        # Results storage
        self.results = {
            'dense_baseline': None,
            'sparse_experiments': [],
            'config': vars(config)
        }
    
    def run_full_experiment(self):
        """Run complete Phase-1 Early Ticket Hypothesis experiments"""
        print("Starting Phase-1 Early Ticket Hypothesis Experiments")
        print(f"Configuration: {self.config.DATASET} + {self.config.MODEL}")
        print(f"Experiment directory: {self.exp_dir}")
        print(f"Device: {self.device}")
        
        total_experiments = (len(self.config.CHECKPOINT_PERCENTAGES) * 
                           len(self.config.SPARSITY_LEVELS) * 
                           len(self.config.MASK_METHODS) * 
                           len(self.config.REGIMES)) + 1
        print(f"Total planned experiments: {total_experiments}")
        
        experiment_count = 0
        
        # Step 1: Dense baseline
        print("\n" + "="*50)
        print("PHASE 1: DENSE BASELINE")
        print("="*50)
        dense_results = self.run_dense_baseline()
        self.results['dense_baseline'] = dense_results
        
        # Step 2: Sparse experiments
        print("\n" + "="*50)
        print("PHASE 1: SPARSE SUBNETWORK EXPERIMENTS")
        print("="*50)
        
        dense_accuracy = dense_results['final_accuracy']
        checkpoints = dense_results['checkpoints']
        
        for checkpoint_pct in self.config.CHECKPOINT_PERCENTAGES:
            if checkpoint_pct not in checkpoints:
                print(f"Warning: Checkpoint {checkpoint_pct}% not found, skipping...")
                continue
                
            checkpoint = checkpoints[checkpoint_pct]
            checkpoint_weights = checkpoint['state_dict']
            
            for sparsity in self.config.SPARSITY_LEVELS:
                for mask_method in self.config.MASK_METHODS:
                    for regime in self.config.REGIMES:
                        experiment_count += 1
                        print(f"\nExperiment {experiment_count}/{total_experiments}")
                        print(f"Checkpoint: {checkpoint_pct}%, Sparsity: {sparsity*100:.0f}%, Method: {mask_method}, Regime: {regime}")
                        
                        # Run single sparse experiment
                        result = self.run_single_sparse_experiment(
                            checkpoint_pct, sparsity, mask_method, regime, 
                            checkpoint_weights, dense_accuracy
                        )
                        
                        self.results['sparse_experiments'].append(result)
                        
                        # Save intermediate results
                        self.save_results()
        
        print(f"\nCompleted {experiment_count} sparse experiments!")
        
        # Step 3: Analysis
        print("\n" + "="*50)
        print("PHASE 1: ANALYSIS")
        print("="*50)
        
        analyzer = ExperimentAnalyzer(self.results, self.config)
        analysis_results = analyzer.run_full_analysis()
        
        # Save analysis
        with open(os.path.join(self.exp_dir, 'analysis.json'), 'w') as f:
            json.dump(analysis_results, f, indent=2)
        
        # Final save
        self.save_results()
        
        print(f"\nExperiment completed! Results saved to: {self.exp_dir}")
        return self.results, analysis_results
    
    def save_results(self):
        """Save current results to disk"""
        # Save JSON summary
        json_results = {
            'dense_baseline': {
                'final_accuracy': self.results['dense_baseline']['final_accuracy'] if self.results['dense_baseline'] else None,
                'training_time': self.results['dense_baseline']['training_time'] if self.results['dense_baseline'] else None,
            } if self.results['dense_baseline'] else None,
            'sparse_experiments': self.results['sparse_experiments'],
            'config': self.results['config']
        }
        
        with open(os.path.join(self.exp_dir, 'results.json'), 'w') as f:
            json.dump(json_results, f, indent=2)
        
        # Save full results with pickle
        with open(os.path.join(self.exp_dir, 'results.pkl'), 'wb') as f:
            pickle.dump(self.results, f)
    
    def run_dense_baseline(self) -> Dict:
        """Run dense baseline experiment"""
        model = ResNet18(num_classes=self.config.NUM_CLASSES).to(self.device)
        trainer = Trainer(model, self.train_loader, self.test_loader, 
                         self.config, self.device)
        
        results = trainer.train_dense_baseline()
        
        # Save dense model and results
        torch.save(model.state_dict(), os.path.join(self.exp_dir, 'dense_model.pth'))
        
        with open(os.path.join(self.exp_dir, 'dense_results.json'), 'w') as f:
            # Convert non-serializable data
            serializable_results = {
                'final_accuracy': results['final_accuracy'],
                'training_time': results['training_time'],
                'train_accuracies': results['train_accuracies'],
                'test_accuracies': results['test_accuracies']
            }
            json.dump(serializable_results, f, indent=2)
        
        return results
    
    def run_sparse_experiments(self, dense_results) -> List[Dict]:
        """Run all sparse subnetwork experiments"""
        results = []
        
        return results
    
    def run_single_sparse_experiment(self, checkpoint_pct: float, sparsity: float, 
                                   mask_method: str, regime: str, 
                                   checkpoint_weights: Dict, dense_accuracy: float) -> Dict:
        """Run a single sparse subnetwork experiment"""
        
        # Create fresh model
        model = ResNet18(num_classes=self.config.NUM_CLASSES).to(self.device)
        
        # Load checkpoint weights for mask generation
        model.load_state_dict(checkpoint_weights)
        
        # Generate mask
        mask_fn = get_mask_method(mask_method)
        if mask_method == 'snip':
            mask = mask_fn(model, self.train_loader, sparsity, self.device, num_batches=1)
        else:
            mask = mask_fn(model, sparsity, self.device)
        
        # Prepare model based on regime
        if regime == 'reinit':
            # Reinitialize weights but keep the same mask
            reinitialize_weights(model)
            checkpoint_weights_to_use = None
        else:  # inherit
            checkpoint_weights_to_use = checkpoint_weights
        
        # Train sparse model
        trainer = Trainer(model, self.train_loader, self.test_loader, 
                         self.config, self.device)
        sparse_results = trainer.train_sparse_model(mask, checkpoint_weights_to_use)
        
        # Calculate metrics
        accuracy_gap = dense_accuracy - sparse_results['final_accuracy']
        accuracy_ratio = sparse_results['final_accuracy'] / dense_accuracy
        
        result = {
            'checkpoint_pct': checkpoint_pct,
            'sparsity': sparsity,
            'mask_method': mask_method,
            'regime': regime,
            'final_accuracy': sparse_results['final_accuracy'],
            'actual_sparsity': sparse_results['sparsity'],
            'training_time': sparse_results['training_time'],
            'accuracy_gap': accuracy_gap,
            'accuracy_ratio': accuracy_ratio,
            'dense_accuracy': dense_accuracy
        }
        
        print(f"Result: {sparse_results['final_accuracy']:.2f}% (gap: {accuracy_gap:.2f}%, ratio: {accuracy_ratio:.3f})")
        
        return result
def main(
):
    """Main entry point"""
    # Set random seeds for reproducibility
    torch.manual_seed(Config.SEEDS[0])
    np.random.seed(Config.SEEDS[0])
    
    config = Config()
    runner = ExperimentRunner(config)
    results, analysis = runner.run_full_experiment()
    
    return results, analysis

if __name__ == "__main__":
    main()