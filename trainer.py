"""
Training utilities for Early Ticket Hypothesis experiments
Handles dense baseline and sparse subnetwork training
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
import os
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from pruning import apply_mask, get_sparsity

class Trainer:
    def __init__(self, model, train_loader, test_loader, config, device):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.config = config
        self.device = device
        
        # Training components
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None
        self.scheduler = None
        
        # Tracking
        self.train_losses = []
        self.train_accuracies = []
        self.test_accuracies = []
        self.checkpoints = {}
        
    def setup_optimizer(self):
        """Setup optimizer and scheduler"""
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.config.LR,
            momentum=self.config.MOMENTUM,
            weight_decay=self.config.WEIGHT_DECAY
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer, 
            T_max=self.config.EPOCHS
        )
    
    def train_epoch(self, epoch: int, mask: Optional[Dict[str, torch.Tensor]] = None) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS}')
        
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            
            # Apply mask after gradient computation (for sparse training)
            if mask is not None:
                with torch.no_grad():
                    for name, param in self.model.named_parameters():
                        if name in mask and param.grad is not None:
                            param.grad *= mask[name]
            
            self.optimizer.step()
            
            # Apply mask after weight update (maintain sparsity)
            if mask is not None:
                apply_mask(self.model, mask)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            # Update progress bar
            if batch_idx % self.config.LOG_INTERVAL == 0:
                acc = 100. * correct / total
                pbar.set_postfix({
                    'Loss': f'{running_loss/(batch_idx+1):.3f}',
                    'Acc': f'{acc:.2f}%'
                })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def test(self) -> float:
        """Evaluate model on test set"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        accuracy = 100. * correct / total
        return accuracy
    
    def save_checkpoint(self, epoch: int, step: int, total_steps: int):
        """Save model checkpoint at specified training percentage"""
        checkpoint_pct = (step / total_steps) * 100
        
        if any(abs(checkpoint_pct - pct) < 0.1 for pct in self.config.CHECKPOINT_PERCENTAGES):
            # Find the closest checkpoint percentage
            closest_pct = min(self.config.CHECKPOINT_PERCENTAGES, 
                            key=lambda x: abs(x - checkpoint_pct))
            
            if closest_pct not in self.checkpoints:
                checkpoint = {
                    'epoch': epoch,
                    'step': step,
                    'percentage': closest_pct,
                    'state_dict': self.model.state_dict().copy(),
                    'optimizer': self.optimizer.state_dict(),
                    'test_accuracy': self.test()
                }
                
                self.checkpoints[closest_pct] = checkpoint
                print(f"Saved checkpoint at {closest_pct}% training ({step}/{total_steps} steps)")
    
    def train_dense_baseline(self) -> Dict:
        """Train dense baseline model"""
        print("Training dense baseline...")
        self.setup_optimizer()
        
        total_steps = len(self.train_loader) * self.config.EPOCHS
        current_step = 0
        
        start_time = time.time()
        
        for epoch in range(self.config.EPOCHS):
            # Train epoch
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Test accuracy
            test_acc = self.test()
            
            # Update scheduler
            self.scheduler.step()
            
            # Save metrics
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.test_accuracies.append(test_acc)
            
            # Save checkpoints during training
            for _ in range(len(self.train_loader)):
                current_step += 1
                self.save_checkpoint(epoch, current_step, total_steps)
            
            print(f'Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')
        
        training_time = time.time() - start_time
        final_accuracy = self.test_accuracies[-1]
        
        results = {
            'final_accuracy': final_accuracy,
            'training_time': training_time,
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'test_accuracies': self.test_accuracies,
            'checkpoints': self.checkpoints
        }
        
        print(f"Dense baseline completed: {final_accuracy:.2f}% accuracy in {training_time:.1f}s")
        return results
    
    def train_sparse_model(self, mask: Dict[str, torch.Tensor], 
                          checkpoint_weights: Optional[Dict] = None) -> Dict:
        """Train sparse model with given mask"""
        
        # Apply initial mask
        apply_mask(self.model, mask)
        
        # Load checkpoint weights if provided (inherit regime)
        if checkpoint_weights is not None:
            self.model.load_state_dict(checkpoint_weights)
            apply_mask(self.model, mask)  # Reapply mask after loading weights
        
        self.setup_optimizer()
        
        sparsity = get_sparsity(self.model)
        print(f"Training sparse model (sparsity: {sparsity:.1%})...")
        
        start_time = time.time()
        
        for epoch in range(self.config.EPOCHS):
            # Train epoch with mask
            train_loss, train_acc = self.train_epoch(epoch, mask)
            
            # Test accuracy
            test_acc = self.test()
            
            # Update scheduler
            self.scheduler.step()
            
            # Save metrics
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.test_accuracies.append(test_acc)
            
            if epoch % 20 == 0 or epoch == self.config.EPOCHS - 1:
                print(f'Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')
        
        training_time = time.time() - start_time
        final_accuracy = self.test_accuracies[-1]
        
        results = {
            'final_accuracy': final_accuracy,
            'training_time': training_time,
            'sparsity': sparsity,
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'test_accuracies': self.test_accuracies
        }
        
        return results