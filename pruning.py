"""
Pruning methods for generating sparse subnetworks
Implements: Random, Magnitude, and SNIP pruning
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List

def apply_mask(model: nn.Module, mask: Dict[str, torch.Tensor]):
    """Apply pruning mask to model parameters"""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in mask:
                param.data *= mask[name]

def get_sparsity(model: nn.Module) -> float:
    """Calculate current sparsity of the model"""
    total_params = 0
    zero_params = 0
    
    for param in model.parameters():
        total_params += param.numel()
        zero_params += (param == 0).sum().item()
    
    return zero_params / total_params

def random_mask(model: nn.Module, sparsity: float, device: torch.device) -> Dict[str, torch.Tensor]:
    """
    Generate random pruning mask
    Args:
        model: Neural network model
        sparsity: Target sparsity level (0.0 to 1.0)
        device: Device to create mask on
    """
    mask = {}
    
    for name, param in model.named_parameters():
        if 'weight' in name and param.dim() > 1:  # Only prune weight matrices
            mask_tensor = torch.rand_like(param, device=device)
            threshold = torch.quantile(mask_tensor.flatten(), sparsity)
            mask[name] = (mask_tensor >= threshold).float()
        else:
            mask[name] = torch.ones_like(param, device=device)
    
    return mask

def magnitude_mask(model: nn.Module, sparsity: float, device: torch.device) -> Dict[str, torch.Tensor]:
    """
    Generate magnitude-based pruning mask (classic LTH)
    Keeps weights with largest absolute values
    """
    mask = {}
    
    for name, param in model.named_parameters():
        if 'weight' in name and param.dim() > 1:  # Only prune weight matrices
            abs_weights = torch.abs(param.data)
            threshold = torch.quantile(abs_weights.flatten(), sparsity)
            mask[name] = (abs_weights >= threshold).float()
        else:
            mask[name] = torch.ones_like(param, device=device)
    
    return mask

def snip_mask(model: nn.Module, train_loader, sparsity: float, device: torch.device, 
              num_batches: int = 1) -> Dict[str, torch.Tensor]:
    """
    Generate SNIP (Single-shot Network Pruning) mask
    Based on gradient information at initialization
    """
    model.eval()
    
    # Collect gradients
    gradients = {}
    
    for batch_idx, (data, target) in enumerate(train_loader):
        if batch_idx >= num_batches:
            break
            
        data, target = data.to(device), target.to(device)
        
        # Forward pass
        output = model(data)
        loss = nn.CrossEntropyLoss()(output, target)
        
        # Backward pass
        model.zero_grad()
        loss.backward()
        
        # Collect gradients
        for name, param in model.named_parameters():
            if param.grad is not None:
                if name not in gradients:
                    gradients[name] = torch.zeros_like(param.data)
                gradients[name] += torch.abs(param.grad.data)
    
    # Generate mask based on gradient magnitude
    mask = {}
    
    for name, param in model.named_parameters():
        if 'weight' in name and param.dim() > 1 and name in gradients:
            # SNIP score: |weight * gradient|
            scores = torch.abs(param.data * gradients[name])
            threshold = torch.quantile(scores.flatten(), sparsity)
            mask[name] = (scores >= threshold).float()
        else:
            mask[name] = torch.ones_like(param, device=device)
    
    return mask

def get_mask_method(method_name: str):
    """Get mask generation function by name"""
    methods = {
        'random': random_mask,
        'magnitude': magnitude_mask,
        'snip': snip_mask
    }
    
    if method_name not in methods:
        raise ValueError(f"Unknown mask method: {method_name}")
    
    return methods[method_name]

def reinitialize_weights(model: nn.Module):
    """Reinitialize model weights (for reinit regime)"""
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)