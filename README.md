# Early Ticket Hypothesis - Phase 1 Experiments

This repository implements **Phase-1** of the Early Ticket Hypothesis research project, testing whether high-performing sparse subnetworks exist very early in training for large neural models.

## 🎯 Research Question

**Does a high-performing sparse subnetwork exist very early in training for large neural models?**

If YES → Genetic Algorithm (GA) search is justified  
If NO → GA is pointless, stop project

## 📋 Phase-1 Hypotheses

We test three falsifiable hypotheses:

1. **H1 - Early Ticket Hypothesis**: A sparse subnetwork extracted at ≤5% training steps can reach ≥95% of dense model accuracy
2. **H2 - Weight Inheritance Matters**: Sparse subnetworks that inherit early weights outperform those that are re-initialized  
3. **H3 - Signal Exists Before Full Learning**: Performance at early checkpoints correlates with final performance (rank correlation > 0.5)

**Fail all three → STOP PROJECT**

## 🏗️ Experiment Design

### Model & Dataset
- **Vision Track**: CIFAR-100 + ResNet-18 (mandatory starting point)
- **Training**: 200 epochs, SGD + momentum, cosine LR schedule

### Experiment Matrix
- **Checkpoints**: 1%, 3%, 5% of training
- **Sparsity Levels**: 50%, 80%, 90%
- **Mask Methods**: Random, Magnitude, SNIP
- **Regimes**: Weight Inheritance vs Re-initialization

**Total**: 54 sparse experiments + 1 dense baseline = 55 experiments

### Critical Analyses
1. **Early Ticket Curve**: Accuracy vs checkpoint percentage
2. **Inheritance Gap**: Inherited vs reinit performance comparison
3. **Sparsity Tolerance**: Performance degradation at high sparsity
4. **Correlation Test**: Early vs final performance correlation

## 🚀 Quick Start

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Test Setup
```bash
python test_setup.py
```

### 3. Run Phase-1 Experiments
```bash
python run_phase1.py
```

## 📁 Project Structure

```
├── config.py              # Experiment configuration
├── models.py              # ResNet-18 implementation
├── data_loader.py         # CIFAR-100 data loading
├── trainer.py             # Training utilities
├── pruning.py             # Mask generation methods
├── analysis.py            # Phase-1 analysis framework
├── experiment_runner.py   # Main experiment coordinator
├── run_phase1.py          # Quick start script
├── test_setup.py          # Setup verification
└── requirements.txt       # Dependencies
```

## 📊 Expected Results

### Pass Criteria (Proceed to Phase-2)
Need **at least 2 of 4** criteria:
- ✅ 80% sparse @ ≤3% accuracy loss
- ✅ Inherited >> reinit performance  
- ✅ Early performance predicts final performance
- ✅ 5% checkpoint nearly matches full dense

### Kill Criteria (Stop Project)
- ❌ Early sparse models collapse
- ❌ Reinit ≈ inherited performance
- ❌ No correlation between early and final performance
- ❌ >5% accuracy loss at 80% sparsity

## 🔬 Technical Details

### Training Configuration
- **Optimizer**: SGD (momentum=0.9, weight_decay=5e-4)
- **Learning Rate**: 0.1 with cosine annealing
- **Batch Size**: 128
- **Epochs**: 200

### Mask Generation
- **Random**: Uniform random pruning (baseline)
- **Magnitude**: Keep largest |weights| (classic LTH)
- **SNIP**: Gradient-based importance at initialization

### Reproducibility
- Fixed random seeds: [42, 123, 456]
- Deterministic operations where possible
- All hyperparameters from literature standards

## 📈 Output

The experiments generate:
- **Results**: JSON summaries + pickle files with full data
- **Analysis**: Statistical tests and decision framework
- **Plots**: Visualization of all 4 critical analyses
- **Decision**: Clear PROCEED/KILL recommendation

## ⏱️ Runtime Estimates

- **Dense baseline**: ~30 minutes
- **Each sparse experiment**: ~10 minutes  
- **Total time**: ~10 hours (54 sparse + 1 dense)

*Times vary based on hardware (GPU recommended)*

## 🔄 Next Steps

### If Phase-1 PASSES:
Implement Phase-2 genetic algorithm for optimized sparse subnetwork search

### If Phase-1 FAILS:
- Try different model architectures
- Test on different datasets
- Consider alternative sparsity methods
- Or conclude early tickets don't exist for this setup

## 📚 References

This implementation follows the methodology from:
- Lottery Ticket Hypothesis (Frankle & Carbin, 2019)
- Early-Bird Tickets (You et al., 2019)  
- RigL (Evci et al., 2020)
- SNIP (Lee et al., 2018)

## 🤝 Contributing

This is a research implementation. Key areas for extension:
- Additional model architectures
- Different datasets (language models, etc.)
- Alternative pruning methods
- Improved analysis frameworks