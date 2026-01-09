"""
Analysis module for Phase-1 Early Ticket Hypothesis experiments
Implements the 4 critical analyses from the research plan
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from typing import Dict
import os

class ExperimentAnalyzer:
    def __init__(self, results: Dict, config):
        self.results = results
        self.config = config
        self.dense_accuracy = results['dense_baseline']['final_accuracy']
        self.sparse_results = results['sparse_experiments']
        
    def run_full_analysis(self) -> Dict:
        """Run all Phase-1 analyses and return results"""
        print("Running Phase-1 Analysis...")
        
        analysis_results = {}
        analysis_results['early_ticket_curve'] = self.analyze_early_ticket_curve()
        analysis_results['inheritance_gap'] = self.analyze_inheritance_gap()
        analysis_results['sparsity_tolerance'] = self.analyze_sparsity_tolerance()
        analysis_results['correlation_test'] = self.analyze_correlation()
        analysis_results['phase1_decision'] = self.make_phase1_decision(analysis_results)
        
        return analysis_results
    
    def analyze_early_ticket_curve(self) -> Dict:
        """Analysis 1: Early Ticket Curve"""
        results_by_checkpoint = {}
        
        for result in self.sparse_results:
            checkpoint_pct = result['checkpoint_pct']
            if checkpoint_pct not in results_by_checkpoint:
                results_by_checkpoint[checkpoint_pct] = []
            results_by_checkpoint[checkpoint_pct].append(result['final_accuracy'])
        
        checkpoint_means = {}
        for pct, accuracies in results_by_checkpoint.items():
            checkpoint_means[pct] = np.mean(accuracies)
        
        improvement_1_to_5 = None
        if 1 in checkpoint_means and 5 in checkpoint_means:
            improvement_1_to_5 = checkpoint_means[5] - checkpoint_means[1]
        
        threshold_met = False
        if 5 in checkpoint_means:
            accuracy_ratio = checkpoint_means[5] / self.dense_accuracy
            threshold_met = accuracy_ratio >= self.config.EARLY_TICKET_THRESHOLD
        
        return {
            'checkpoint_accuracies': checkpoint_means,
            'improvement_1_to_5': improvement_1_to_5,
            'threshold_met': threshold_met,
            'dense_accuracy': self.dense_accuracy
        }
    
    def analyze_inheritance_gap(self) -> Dict:
        """Analysis 2: Inheritance Gap"""
        inherit_results = [r for r in self.sparse_results if r['regime'] == 'inherit']
        reinit_results = [r for r in self.sparse_results if r['regime'] == 'reinit']
        
        inherit_grouped = {}
        reinit_grouped = {}
        
        for result in inherit_results:
            key = (result['checkpoint_pct'], result['sparsity'], result['mask_method'])
            if key not in inherit_grouped:
                inherit_grouped[key] = []
            inherit_grouped[key].append(result['final_accuracy'])
        
        for result in reinit_results:
            key = (result['checkpoint_pct'], result['sparsity'], result['mask_method'])
            if key not in reinit_grouped:
                reinit_grouped[key] = []
            reinit_grouped[key].append(result['final_accuracy'])
        
        gaps = []
        for key in inherit_grouped:
            if key in reinit_grouped:
                inherit_acc = np.mean(inherit_grouped[key])
                reinit_acc = np.mean(reinit_grouped[key])
                gap = inherit_acc - reinit_acc
                gaps.append(gap)
        
        mean_gap = np.mean(gaps) if gaps else 0
        gap_significant = mean_gap >= self.config.INHERITANCE_GAP_THRESHOLD
        
        return {
            'mean_inheritance_gap': mean_gap,
            'all_gaps': gaps,
            'gap_significant': gap_significant,
            'threshold': self.config.INHERITANCE_GAP_THRESHOLD
        }
    
    def analyze_sparsity_tolerance(self) -> Dict:
        """Analysis 3: Sparsity Tolerance"""
        sparsity_results = {}
        
        for result in self.sparse_results:
            sparsity = result['sparsity']
            if sparsity not in sparsity_results:
                sparsity_results[sparsity] = []
            sparsity_results[sparsity].append(result['final_accuracy'])
        
        best_at_sparsity = {}
        for sparsity, accuracies in sparsity_results.items():
            best_at_sparsity[sparsity] = max(accuracies)
        
        sparsity_80_performance = None
        sparsity_80_gap = None
        tolerance_met = False
        
        if 0.8 in best_at_sparsity:
            sparsity_80_performance = best_at_sparsity[0.8]
            sparsity_80_gap = self.dense_accuracy - sparsity_80_performance
            tolerance_met = sparsity_80_gap <= self.config.SPARSITY_TOLERANCE * 100
        
        return {
            'best_at_sparsity': best_at_sparsity,
            'sparsity_80_performance': sparsity_80_performance,
            'sparsity_80_gap': sparsity_80_gap,
            'tolerance_met': tolerance_met,
            'threshold': self.config.SPARSITY_TOLERANCE * 100
        }
    
    def analyze_correlation(self) -> Dict:
        """Analysis 4: Correlation Test"""
        dense_checkpoints = self.results['dense_baseline']['checkpoints']
        
        early_accuracies = []
        final_accuracies = []
        
        for checkpoint_pct, checkpoint_data in dense_checkpoints.items():
            early_acc = checkpoint_data['test_accuracy']
            
            checkpoint_sparse_results = [r for r in self.sparse_results 
                                       if r['checkpoint_pct'] == checkpoint_pct]
            
            if checkpoint_sparse_results:
                best_sparse_acc = max(r['final_accuracy'] for r in checkpoint_sparse_results)
                early_accuracies.append(early_acc)
                final_accuracies.append(best_sparse_acc)
        
        correlation = None
        p_value = None
        correlation_significant = False
        
        if len(early_accuracies) >= 2:
            correlation, p_value = spearmanr(early_accuracies, final_accuracies)
            correlation_significant = correlation >= self.config.CORRELATION_THRESHOLD
        
        return {
            'correlation': correlation,
            'p_value': p_value,
            'correlation_significant': correlation_significant,
            'threshold': self.config.CORRELATION_THRESHOLD,
            'early_accuracies': early_accuracies,
            'final_accuracies': final_accuracies
        }
    
    def make_phase1_decision(self, analysis_results: Dict) -> Dict:
        """Make Phase-1 kill/go decision based on analysis results"""
        criteria = {
            'early_ticket_exists': analysis_results['early_ticket_curve']['threshold_met'],
            'inheritance_matters': analysis_results['inheritance_gap']['gap_significant'],
            'sparsity_tolerance': analysis_results['sparsity_tolerance']['tolerance_met'],
            'correlation_exists': analysis_results['correlation_test']['correlation_significant']
        }
        
        criteria_met = sum(criteria.values())
        proceed_to_phase2 = criteria_met >= 2
        
        decision = {
            'criteria': criteria,
            'criteria_met': criteria_met,
            'proceed_to_phase2': proceed_to_phase2,
            'recommendation': 'PROCEED TO PHASE-2' if proceed_to_phase2 else 'KILL PROJECT'
        }
        
        print("\n" + "="*60)
        print("PHASE-1 DECISION")
        print("="*60)
        print(f"Criteria met: {criteria_met}/4")
        for criterion, met in criteria.items():
            status = "✓" if met else "✗"
            print(f"{status} {criterion}: {met}")
        print(f"\nRecommendation: {decision['recommendation']}")
        print("="*60)
        
        return decision