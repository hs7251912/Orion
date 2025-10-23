import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.models.builder import LOSSES


@LOSSES.register_module()
class GRPOLoss(nn.Module):
    """
    Group Relative Policy Optimization (GRPO) Loss for trajectory planning.
    
    This loss implements the GRPO algorithm for reinforcement learning on trajectory generation,
    where we sample K trajectories per state and use group-based baselines.
    """
    
    def __init__(self, 
                 loss_weight=1.0,
                 kl_coeff=0.05,
                 normalize_adv=True,
                 clip_adv=None):
        """
        Args:
            loss_weight (float): Weight for the overall GRPO loss
            kl_coeff (float): KL divergence coefficient for regularization
            normalize_adv (bool): Whether to normalize advantages within each group
            clip_adv (float, optional): Clip advantages to [-clip_adv, clip_adv] if not None
        """
        super().__init__()
        self.loss_weight = loss_weight
        self.kl_coeff = kl_coeff
        self.normalize_adv = normalize_adv
        self.clip_adv = clip_adv
    
    def forward(self, 
                logprobs, 
                rewards, 
                ref_logprobs=None, 
                masks=None):
        """
        Compute GRPO loss.
        
        Args:
            logprobs (torch.Tensor): Log probabilities from current policy [B, K]
            rewards (torch.Tensor): Rewards for each trajectory [B, K]
            ref_logprobs (torch.Tensor, optional): Reference log probabilities [B, K]
            masks (torch.Tensor, optional): Valid trajectory masks [B, K]
            
        Returns:
            torch.Tensor: GRPO loss value
        """
        B, K = logprobs.shape
        device = logprobs.device
        
        # Apply masks if provided
        if masks is not None:
            logprobs = logprobs * masks
            rewards = rewards * masks
            if ref_logprobs is not None:
                ref_logprobs = ref_logprobs * masks
        
        # Compute group baseline (mean reward within each group)
        baseline = rewards.mean(dim=-1, keepdim=True)  # [B, 1]
        
        # Compute advantages
        advantages = rewards - baseline  # [B, K]
        
        # Normalize advantages within each group if specified
        if self.normalize_adv:
            # Only normalize if we have valid samples
            valid_mask = masks if masks is not None else torch.ones_like(advantages)
            valid_count = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1)
            
            adv_mean = (advantages * valid_mask).sum(dim=-1, keepdim=True) / valid_count
            adv_var = (((advantages - adv_mean) * valid_mask) ** 2).sum(dim=-1, keepdim=True) / valid_count
            adv_std = torch.sqrt(adv_var + 1e-8)
            
            advantages = (advantages - adv_mean) / (adv_std + 1e-8)
        
        # Clip advantages if specified
        if self.clip_adv is not None:
            advantages = torch.clamp(advantages, -self.clip_adv, self.clip_adv)
        
        # Policy loss: maximize advantage-weighted log probabilities
        policy_loss = -(advantages.detach() * logprobs).mean()
        
        # KL regularization loss
        kl_loss = torch.tensor(0.0, device=device)
        if ref_logprobs is not None and self.kl_coeff > 0:
            kl_div = logprobs - ref_logprobs
            if masks is not None:
                kl_div = kl_div * masks
                kl_loss = (kl_div * masks).sum() / masks.sum().clamp(min=1)
            else:
                kl_loss = kl_div.mean()
            kl_loss = self.kl_coeff * kl_loss
        
        # Total loss
        total_loss = self.loss_weight * (policy_loss + kl_loss)
        
        return total_loss
    
    def compute_metrics(self, 
                       logprobs, 
                       rewards, 
                       ref_logprobs=None, 
                       masks=None):
        """
        Compute additional metrics for logging and monitoring.
        
        Args:
            logprobs (torch.Tensor): Log probabilities from current policy [B, K]
            rewards (torch.Tensor): Rewards for each trajectory [B, K]
            ref_logprobs (torch.Tensor, optional): Reference log probabilities [B, K]
            masks (torch.Tensor, optional): Valid trajectory masks [B, K]
            
        Returns:
            dict: Dictionary of metrics
        """
        with torch.no_grad():
            metrics = {}
            
            # Apply masks if provided
            if masks is not None:
                valid_rewards = rewards * masks
                valid_logprobs = logprobs * masks
                valid_count = masks.sum()
                
                if valid_count > 0:
                    metrics['reward_mean'] = (valid_rewards.sum() / valid_count).item()
                    metrics['reward_std'] = ((valid_rewards - metrics['reward_mean']) ** 2 * masks).sum().sqrt().item() / valid_count.sqrt().item()
                else:
                    metrics['reward_mean'] = 0.0
                    metrics['reward_std'] = 0.0
            else:
                metrics['reward_mean'] = rewards.mean().item()
                metrics['reward_std'] = rewards.std().item()
            
            # Baseline metrics
            baseline = rewards.mean(dim=-1, keepdim=True)
            advantages = rewards - baseline
            
            if masks is not None:
                valid_adv = advantages * masks
                if masks.sum() > 0:
                    metrics['advantage_mean'] = (valid_adv.sum() / masks.sum()).item()
                    metrics['advantage_std'] = valid_adv.std().item()
                else:
                    metrics['advantage_mean'] = 0.0
                    metrics['advantage_std'] = 0.0
            else:
                metrics['advantage_mean'] = advantages.mean().item()
                metrics['advantage_std'] = advantages.std().item()
            
            # KL divergence metrics
            if ref_logprobs is not None:
                kl_div = logprobs - ref_logprobs
                if masks is not None:
                    valid_kl = kl_div * masks
                    if masks.sum() > 0:
                        metrics['kl_divergence'] = (valid_kl.sum() / masks.sum()).item()
                    else:
                        metrics['kl_divergence'] = 0.0
                else:
                    metrics['kl_divergence'] = kl_div.mean().item()
            
            return metrics


@LOSSES.register_module()
class WeightedGRPOLoss(GRPOLoss):
    """
    Weighted GRPO Loss that allows different weights for different samples or timesteps.
    """
    
    def forward(self, 
                logprobs, 
                rewards, 
                ref_logprobs=None, 
                masks=None,
                sample_weights=None):
        """
        Compute weighted GRPO loss.
        
        Args:
            logprobs (torch.Tensor): Log probabilities from current policy [B, K]
            rewards (torch.Tensor): Rewards for each trajectory [B, K]
            ref_logprobs (torch.Tensor, optional): Reference log probabilities [B, K]
            masks (torch.Tensor, optional): Valid trajectory masks [B, K]
            sample_weights (torch.Tensor, optional): Sample importance weights [B, K]
            
        Returns:
            torch.Tensor: Weighted GRPO loss value
        """
        if sample_weights is None:
            return super().forward(logprobs, rewards, ref_logprobs, masks)
        
        B, K = logprobs.shape
        device = logprobs.device
        
        # Apply masks and weights
        if masks is not None:
            effective_weights = sample_weights * masks
            logprobs = logprobs * masks
            rewards = rewards * masks
            if ref_logprobs is not None:
                ref_logprobs = ref_logprobs * masks
        else:
            effective_weights = sample_weights
        
        # Weighted group baseline
        weight_sum = effective_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        baseline = (rewards * effective_weights).sum(dim=-1, keepdim=True) / weight_sum
        
        # Compute advantages
        advantages = rewards - baseline
        
        # Normalize advantages if specified
        if self.normalize_adv:
            weighted_mean = (advantages * effective_weights).sum(dim=-1, keepdim=True) / weight_sum
            weighted_var = (((advantages - weighted_mean) ** 2) * effective_weights).sum(dim=-1, keepdim=True) / weight_sum
            weighted_std = torch.sqrt(weighted_var + 1e-8)
            advantages = (advantages - weighted_mean) / (weighted_std + 1e-8)
        
        # Clip advantages if specified
        if self.clip_adv is not None:
            advantages = torch.clamp(advantages, -self.clip_adv, self.clip_adv)
        
        # Weighted policy loss
        policy_loss = -(advantages.detach() * logprobs * effective_weights).sum() / effective_weights.sum().clamp(min=1e-8)
        
        # KL regularization loss
        kl_loss = torch.tensor(0.0, device=device)
        if ref_logprobs is not None and self.kl_coeff > 0:
            kl_div = logprobs - ref_logprobs
            weighted_kl = kl_div * effective_weights
            kl_loss = self.kl_coeff * (weighted_kl.sum() / effective_weights.sum().clamp(min=1e-8))
        
        # Total loss
        total_loss = self.loss_weight * (policy_loss + kl_loss)
        
        return total_loss


def test_grpo_loss():
    """
    Simple test function for GRPO loss implementations.
    
    Returns:
        bool: True if all tests pass, False otherwise
    """
    import torch
    
    print("Testing GRPO Loss implementations...")
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        B, K = 2, 6  # 2 batches, 6 trajectories per batch
        
        # Create test data
        logprobs = torch.randn(B, K, device=device) * 0.1
        rewards = torch.randn(B, K, device=device) + 1.0
        ref_logprobs = torch.randn(B, K, device=device) * 0.1
        masks = torch.ones(B, K, device=device)
        sample_weights = torch.rand(B, K, device=device) + 0.1
        
        # Test GRPOLoss
        grpo_loss = GRPOLoss(loss_weight=1.0, kl_coeff=0.05, normalize_adv=True)
        
        # Basic forward pass
        loss1 = grpo_loss(logprobs, rewards, ref_logprobs, masks)
        assert torch.isfinite(loss1), "GRPO loss should be finite"
        
        # Forward pass without reference
        loss2 = grpo_loss(logprobs, rewards, masks=masks)
        assert torch.isfinite(loss2), "GRPO loss without ref should be finite"
        
        # Test metrics
        metrics = grpo_loss.compute_metrics(logprobs, rewards, ref_logprobs, masks)
        required_metrics = ['reward_mean', 'reward_std', 'advantage_mean', 'advantage_std', 'kl_divergence']
        for metric in required_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
        
        print(f"✓ GRPOLoss tests passed - loss: {loss1.item():.4f}")
        
        # Test WeightedGRPOLoss
        weighted_loss = WeightedGRPOLoss(normalize_adv=True, clip_adv=5.0)
        
        # With weights
        loss3 = weighted_loss(logprobs, rewards, ref_logprobs, masks, sample_weights)
        assert torch.isfinite(loss3), "Weighted GRPO loss should be finite"
        
        # Without weights (should behave like regular GRPO)
        loss4 = weighted_loss(logprobs, rewards, ref_logprobs, masks)
        assert torch.isfinite(loss4), "Weighted GRPO loss without weights should be finite"
        
        print(f"✓ WeightedGRPOLoss tests passed - loss: {loss3.item():.4f}")
        
        # Test gradient computation
        logprobs_grad = torch.randn(B, K, device=device, requires_grad=True)
        loss_grad = grpo_loss(logprobs_grad, rewards)
        loss_grad.backward()
        assert logprobs_grad.grad is not None, "Gradients should be computed"
        assert torch.isfinite(logprobs_grad.grad).all(), "Gradients should be finite"
        
        print("✓ Gradient computation tests passed")
        
        print("🎉 All GRPO loss tests passed successfully!")
        return True
        
    except Exception as e:
        print(f"✗ GRPO loss test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # Run test when script is executed directly
    success = test_grpo_loss()
    import sys
    sys.exit(0 if success else 1)
