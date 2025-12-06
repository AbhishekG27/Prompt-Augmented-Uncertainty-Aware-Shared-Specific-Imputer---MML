"""
Uncertainty-Aware Prediction Head
Outputs both predictions and uncertainty estimates
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyAwareTaskHead(nn.Module):
    """
    Uncertainty-Aware Task Head
    Outputs predictions and uncertainty estimates (epistemic + aleatoric)
    """
    def __init__(self, input_dim, num_classes, task_type='classification', uncertainty_type='both'):
        super().__init__()
        self.num_classes = num_classes
        self.task_type = task_type
        self.uncertainty_type = uncertainty_type  # 'epistemic', 'aleatoric', or 'both'
        
        # Prediction head
        if task_type == 'classification':
            self.prediction_head = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(input_dim, num_classes)
            )
        else:  # segmentation or regression
            self.prediction_head = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(input_dim, num_classes)
            )
        
        # Uncertainty head (aleatoric uncertainty - data uncertainty)
        if uncertainty_type in ['aleatoric', 'both']:
            if task_type == 'classification':
                self.aleatoric_head = nn.Sequential(
                    nn.Linear(input_dim, input_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(input_dim, num_classes)
                )
            else:
                self.aleatoric_head = nn.Sequential(
                    nn.Linear(input_dim, input_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(input_dim, num_classes)
                )
    
    def forward(self, fused_features, imputation_info=None):
        """
        Args:
            fused_features: Fused features [batch_size, input_dim]
            imputation_info: Dict with z_mu, z_logvar for epistemic uncertainty
        Returns:
            predictions: Task predictions [batch_size, num_classes]
            uncertainty: Uncertainty estimates [batch_size, num_classes] or [batch_size]
        """
        # Get predictions
        predictions = self.prediction_head(fused_features)
        
        # Compute uncertainty
        uncertainty = None
        
        # Epistemic uncertainty (model uncertainty) from VAE imputation
        if self.uncertainty_type in ['epistemic', 'both'] and imputation_info is not None:
            epistemic_uncertainty = self._compute_epistemic_uncertainty(imputation_info)
            uncertainty = epistemic_uncertainty
        
        # Aleatoric uncertainty (data uncertainty)
        if self.uncertainty_type in ['aleatoric', 'both']:
            aleatoric_uncertainty = self._compute_aleatoric_uncertainty(fused_features)
            if uncertainty is not None:
                # Combine epistemic and aleatoric
                uncertainty = uncertainty + aleatoric_uncertainty
            else:
                uncertainty = aleatoric_uncertainty
        
        # If no uncertainty computed, return zero uncertainty
        if uncertainty is None:
            if self.task_type == 'classification':
                uncertainty = torch.zeros_like(predictions)
            else:
                uncertainty = torch.zeros(predictions.shape[0], device=predictions.device)
        
        return predictions, uncertainty
    
    def _compute_epistemic_uncertainty(self, imputation_info):
        """
        Compute epistemic uncertainty from VAE latent variance
        Higher variance in imputed features = higher uncertainty
        """
        if len(imputation_info.get('z_logvar', [])) == 0:
            # No imputation happened, low uncertainty
            return torch.tensor(0.0, device=next(self.parameters()).device)
        
        # Aggregate uncertainty from all imputed modalities
        total_uncertainty = 0.0
        count = 0
        
        for z_logvar in imputation_info['z_logvar']:
            # Convert logvar to variance
            variance = torch.exp(z_logvar)
            # Average variance across latent dimensions
            avg_variance = variance.mean(dim=1)  # [batch_size]
            total_uncertainty += avg_variance
            count += 1
        
        if count > 0:
            epistemic_uncertainty = total_uncertainty / count
        else:
            epistemic_uncertainty = torch.tensor(0.0, device=next(self.parameters()).device)
        
        # Normalize to [0, 1] range for interpretability
        epistemic_uncertainty = torch.sigmoid(epistemic_uncertainty)
        
        # Expand to match prediction shape if needed
        if len(epistemic_uncertainty.shape) == 1 and self.task_type == 'classification':
            epistemic_uncertainty = epistemic_uncertainty.unsqueeze(1).expand(-1, self.num_classes)
        
        return epistemic_uncertainty
    
    def _compute_aleatoric_uncertainty(self, fused_features):
        """
        Compute aleatoric uncertainty (data uncertainty)
        Uses learned variance from the uncertainty head
        """
        # Get log variance from aleatoric head
        log_var = self.aleatoric_head(fused_features)
        
        # Convert to variance and normalize
        variance = torch.exp(log_var)
        
        # For classification, use variance from uncertainty head
        if self.task_type == 'classification':
            # Use variance as uncertainty measure
            # Average variance across classes or use max
            aleatoric_uncertainty = torch.mean(variance, dim=1) if len(variance.shape) > 1 else variance
            aleatoric_uncertainty = torch.sigmoid(aleatoric_uncertainty)  # Normalize to [0, 1]
            
            # Expand to match prediction shape
            if len(aleatoric_uncertainty.shape) == 1:
                aleatoric_uncertainty = aleatoric_uncertainty.unsqueeze(1).expand(-1, self.num_classes)
        else:
            # For regression/segmentation, use variance directly
            aleatoric_uncertainty = torch.mean(variance, dim=1) if len(variance.shape) > 1 else variance
            aleatoric_uncertainty = torch.sigmoid(aleatoric_uncertainty)  # Normalize to [0, 1]
        
        return aleatoric_uncertainty

