import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import json
from tqdm import tqdm
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(__file__))

from data import get_dataset
from config import (
    DatasetConfig, ModelConfig, TrainingConfig,
    MMIMDB_CONFIG, AVMNIST_CONFIG, BRATS_CONFIG,
    MMIMDB_MODEL_CONFIG, AVMNIST_MODEL_CONFIG, BRATS_MODEL_CONFIG
)

# Import PAUIS components
from models.pauis_components import (
    SharedSpecificEncoder, PromptModule, 
    PromptConditionedVAE, ResidualFusion
)
from models.uncertainty_head import UncertaintyAwareTaskHead

class PAUISModel(nn.Module):
    """
    PAUIS: Prompt-Augmented Uncertainty-Aware Shared-Specific Imputer
    Full implementation with:
    - Shared-Specific Encoders (from ShaSpec)
    - Prompt Module (from Missing-Aware Prompts)
    - PC-VAE Imputer (from SMIL + prompt conditioning)
    - Residual Fusion
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Determine number of modalities based on dataset
        if config.specific_dims is None:
            # Default: 2 modalities (image, text) for MM-IMDb
            num_modalities = 2
            specific_dims = [config.shared_dim, config.shared_dim]
        else:
            num_modalities = len(config.specific_dims)
            specific_dims = config.specific_dims
        
        self.num_modalities = num_modalities
        self.specific_dims = specific_dims
        
        # Input dimensions (will be set based on actual data)
        # For MM-IMDb: image ~160, text ~100
        # These will be adjusted in forward pass if needed
        self.image_input_dim = 160  # Default, will adapt
        self.text_input_dim = 100   # Default, will adapt
        
        # Shared-Specific Encoders for each modality
        self.encoders = nn.ModuleDict()
        self.encoders['image'] = SharedSpecificEncoder(
            input_dim=self.image_input_dim,
            shared_dim=config.shared_dim,
            specific_dim=specific_dims[0] if len(specific_dims) > 0 else config.shared_dim
        )
        if num_modalities >= 2:
            self.encoders['text'] = SharedSpecificEncoder(
                input_dim=self.text_input_dim,
                shared_dim=config.shared_dim,
                specific_dim=specific_dims[1] if len(specific_dims) > 1 else config.shared_dim
            )
        
        # Prompt Module
        prompt_dim = config.shared_dim  # Prompt dimension matches shared dimension
        self.prompt_module = PromptModule(
            num_modalities=num_modalities,
            prompt_length=config.prompt_length,
            prompt_dim=prompt_dim,
            prompt_type=config.prompt_type
        )
        
        # PC-VAE Imputer (one per modality that can be missing)
        self.imputers = nn.ModuleDict()
        for i, mod_name in enumerate(['image', 'text', 'audio', 't1', 't1ce', 't2', 'flair'][:num_modalities]):
            self.imputers[mod_name] = PromptConditionedVAE(
                shared_dim=config.shared_dim,
                specific_dim=specific_dims[i] if i < len(specific_dims) else config.shared_dim,
                prompt_dim=prompt_dim,
                latent_dim=config.latent_dim,
                hidden_dim=config.hidden_dim
            )
        
        # Residual Fusion
        self.fusion = ResidualFusion(
            shared_dim=config.shared_dim,
            specific_dim=specific_dims[0] if len(specific_dims) > 0 else config.shared_dim,
            num_modalities=num_modalities,
            output_dim=config.shared_dim
        )
        
        # Uncertainty-aware task head
        self.task_head = UncertaintyAwareTaskHead(
            input_dim=config.shared_dim,
            num_classes=config.num_classes,
            task_type=config.task_type,
            uncertainty_type='both'  # Use both epistemic and aleatoric uncertainty
        )
    
    def _normalize_input(self, x, target_dim, device):
        """Normalize input tensor to target dimension"""
        if x is None:
            return None
        
        if isinstance(x, list):
            # Process list of tensors
            normalized = []
            for item in x:
                if item is not None and isinstance(item, torch.Tensor):
                    item = item.to(device)
                    if len(item.shape) == 0:
                        item = item.unsqueeze(0).unsqueeze(0)
                    elif len(item.shape) == 1:
                        item = item.unsqueeze(0)
                    elif len(item.shape) > 2:
                        item = item.view(item.shape[0], -1)
                    
                    if len(item.shape) >= 2:
                        dim = item.shape[1]
                    else:
                        item = item.flatten()
                        if len(item.shape) == 1:
                            item = item.unsqueeze(0)
                        dim = item.shape[1] if len(item.shape) >= 2 else item.shape[0]
                    
                    if dim != target_dim:
                        if dim < target_dim:
                            padding = torch.zeros(item.shape[0], target_dim - dim, device=device)
                            item = torch.cat([item, padding], dim=1)
                        else:
                            item = item[:, :target_dim]
                    normalized.append(item)
                else:
                    normalized.append(None)
            return normalized
        else:
            # Single tensor
            x = x.to(device)
            if len(x.shape) == 0:
                x = x.unsqueeze(0).unsqueeze(0)
            elif len(x.shape) == 1:
                x = x.unsqueeze(0)
            elif len(x.shape) > 2:
                x = x.view(x.shape[0], -1)
            
            if len(x.shape) >= 2:
                dim = x.shape[1]
            else:
                x = x.flatten()
                if len(x.shape) == 1:
                    x = x.unsqueeze(0)
                dim = x.shape[1] if len(x.shape) >= 2 else x.shape[0]
            
            if dim != target_dim:
                if dim < target_dim:
                    padding = torch.zeros(x.shape[0], target_dim - dim, device=device)
                    x = torch.cat([x, padding], dim=1)
                else:
                    x = x[:, :target_dim]
            return x
    
    def forward(self, batch, return_imputation_info=False, return_actual_features=False):
        """
        Full PAUIS forward pass with:
        1. Shared-Specific feature extraction
        2. Prompt selection and injection
        3. PC-VAE imputation for missing modalities
        4. Residual fusion
        5. Task prediction
        
        Args:
            batch: Dictionary with 'image', 'text', 'missing_mask', 'label'
            return_imputation_info: If True, return imputation details for loss computation
        Returns:
            output: Task predictions [batch_size, num_classes]
            (optional) imputation_info: Dict with z_mu, z_logvar, imputed features for loss
        """
        device = next(self.parameters()).device
        
        # Get batch size
        labels = batch.get('label', None)
        if labels is not None:
            if isinstance(labels, torch.Tensor):
                batch_size = labels.shape[0]
            elif isinstance(labels, list):
                batch_size = len(labels)
            else:
                batch_size = 1
        else:
            batch_size = batch.get('batch_size', 16)
        
        # Get modalities and missing mask
        image = batch.get('image', None)
        text = batch.get('text', None)
        audio = batch.get('audio', None)
        missing_mask = batch.get('missing_mask', [{}] * batch_size)
        
        # Normalize inputs to expected dimensions
        image = self._normalize_input(image, self.image_input_dim, device)
        text = self._normalize_input(text, self.text_input_dim, device)
        
        # ========== STEP 1: Shared-Specific Feature Extraction ==========
        modality_shared_features = {}  # {modality: [batch_size, shared_dim]}
        modality_specific_features = {}  # {modality: [batch_size, specific_dim]}
        
        # Process image
        # Check if image is actually missing (None or all None in list)
        image_missing = (image is None) or (isinstance(image, list) and all(x is None for x in image))
        
        if not image_missing:
            if isinstance(image, list):
                # Handle list case - process individually and stack
                img_shared_list = []
                img_specific_list = []
                for i, img in enumerate(image):
                    if img is not None:
                        shared_ft, specific_ft = self.encoders['image'](img)
                        img_shared_list.append(shared_ft)
                        img_specific_list.append(specific_ft)
                    # Skip None values - don't add zero features here
                
                # Stack and ensure batch size
                if len(img_shared_list) > 0:
                    img_shared = torch.cat(img_shared_list, dim=0)
                    img_specific = torch.cat(img_specific_list, dim=0)
                    if img_shared.shape[0] != batch_size:
                        if img_shared.shape[0] < batch_size:
                            padding = torch.zeros(batch_size - img_shared.shape[0], img_shared.shape[1], device=device)
                            img_shared = torch.cat([img_shared, padding], dim=0)
                            padding = torch.zeros(batch_size - img_specific.shape[0], img_specific.shape[1], device=device)
                            img_specific = torch.cat([img_specific, padding], dim=0)
                        else:
                            img_shared = img_shared[:batch_size]
                            img_specific = img_specific[:batch_size]
                    modality_shared_features['image'] = img_shared
                    modality_specific_features['image'] = img_specific
            else:
                # All images present
                shared_ft, specific_ft = self.encoders['image'](image)
                modality_shared_features['image'] = shared_ft
                modality_specific_features['image'] = specific_ft
        
        # Process text
        # Check if text is actually missing
        text_missing = (text is None) or (isinstance(text, list) and all(x is None for x in text))
        
        if not text_missing and 'text' in self.encoders:
            if isinstance(text, list):
                txt_shared_list = []
                txt_specific_list = []
                for txt in text:
                    if txt is not None:
                        shared_ft, specific_ft = self.encoders['text'](txt)
                        txt_shared_list.append(shared_ft)
                        txt_specific_list.append(specific_ft)
                    # Skip None values - don't add zero features here
                
                if len(txt_shared_list) > 0:
                    txt_shared = torch.cat(txt_shared_list, dim=0)
                    txt_specific = torch.cat(txt_specific_list, dim=0)
                    if txt_shared.shape[0] != batch_size:
                        if txt_shared.shape[0] < batch_size:
                            padding = torch.zeros(batch_size - txt_shared.shape[0], txt_shared.shape[1], device=device)
                            txt_shared = torch.cat([txt_shared, padding], dim=0)
                            padding = torch.zeros(batch_size - txt_specific.shape[0], txt_specific.shape[1], device=device)
                            txt_specific = torch.cat([txt_specific, padding], dim=0)
                        else:
                            txt_shared = txt_shared[:batch_size]
                            txt_specific = txt_specific[:batch_size]
                    modality_shared_features['text'] = txt_shared
                    modality_specific_features['text'] = txt_specific
            else:
                shared_ft, specific_ft = self.encoders['text'](text)
                modality_shared_features['text'] = shared_ft
                modality_specific_features['text'] = specific_ft
        
        # ========== STEP 2: Prompt Selection ==========
        prompts = self.prompt_module.select_prompt(missing_mask)  # [batch_size, prompt_length, prompt_dim or prompt_dim*2]
        # Average prompts to get prompt embeddings for conditioning
        # For attention type, prompts are [prompt_length, prompt_dim*2], so we need to handle this
        if self.config.prompt_type == 'attention':
            # For attention: prompts are [batch_size, prompt_length, prompt_dim*2]
            # Split into K and V, then average each separately, then concatenate
            # Or just take first half (K prompts) for simplicity
            prompt_dim = self.config.shared_dim
            prompt_embeddings = prompts[:, :, :prompt_dim].mean(dim=1)  # [batch_size, prompt_dim]
        else:
            # For input type: prompts are [batch_size, prompt_length, prompt_dim]
            prompt_embeddings = prompts.mean(dim=1)  # [batch_size, prompt_dim]
        
        # ========== STEP 3: Aggregate Shared Features ==========
        # Combine shared features from all available modalities
        available_shared_list = list(modality_shared_features.values())
        if len(available_shared_list) > 0:
            # Ensure all tensors have the same batch size before stacking
            aligned_shared_list = []
            for shared_ft in available_shared_list:
                # Align to batch_size
                if shared_ft.shape[0] != batch_size:
                    if shared_ft.shape[0] < batch_size:
                        # Pad with zeros
                        padding = torch.zeros(batch_size - shared_ft.shape[0], shared_ft.shape[1], device=device)
                        shared_ft = torch.cat([shared_ft, padding], dim=0)
                    else:
                        # Truncate
                        shared_ft = shared_ft[:batch_size]
                aligned_shared_list.append(shared_ft)
            
            # Average shared features from available modalities
            if len(aligned_shared_list) > 1:
                available_shared = torch.stack(aligned_shared_list, dim=0).mean(dim=0)  # [batch_size, shared_dim]
            else:
                available_shared = aligned_shared_list[0]
            
            # Final check: ensure available_shared has correct batch size
            if available_shared.shape[0] != batch_size:
                if available_shared.shape[0] < batch_size:
                    padding = torch.zeros(batch_size - available_shared.shape[0], available_shared.shape[1], device=device)
                    available_shared = torch.cat([available_shared, padding], dim=0)
                else:
                    available_shared = available_shared[:batch_size]
        else:
            # No modalities available - use zeros
            available_shared = torch.zeros(batch_size, self.config.shared_dim, device=device)
        
        # ========== STEP 4: PC-VAE Imputation for Missing Modalities ==========
        imputation_info = {
            'z_mu': [],
            'z_logvar': [],
            'imputed_features': {}
        }
        
        # Determine which modalities are missing by checking missing_mask
        all_modality_names = ['image', 'text', 'audio', 't1', 't1ce', 't2', 'flair'][:self.num_modalities]
        
        # Store actual features BEFORE imputation (for self-supervised reconstruction loss)
        actual_features = {}
        if return_imputation_info and return_actual_features:
            for mod_name in all_modality_names:
                if mod_name in modality_specific_features:
                    actual_features[mod_name] = modality_specific_features[mod_name].clone()
        
        # Check missing_mask to determine which modalities are actually missing
        # missing_mask format: [{'image': True/False, 'text': True/False}, ...] for each sample
        # True means the modality is MISSING
        # For training: we want to impute at least one modality per batch to ensure VAE loss is computed
        modalities_to_impute = []
        
        for mod_name in all_modality_names:
            # Check if this modality is missing
            is_missing = False
            
            # Method 1: Check missing_mask directly (most reliable)
            if isinstance(missing_mask, list) and len(missing_mask) > 0:
                # Count how many samples have this modality missing
                missing_count = sum(1 for mask_dict in missing_mask 
                                  if isinstance(mask_dict, dict) and mask_dict.get(mod_name, False))
                # If any sample is missing, we should impute (for training, impute even if partial)
                if missing_count > 0:
                    is_missing = True
            
            # Method 2: Check if the modality data is None in the batch
            mod_data = batch.get(mod_name, None)
            if mod_data is None or (isinstance(mod_data, list) and all(x is None for x in mod_data)):
                is_missing = True
            
            # Method 3: Fallback - check if modality is not in features (shouldn't happen if above works)
            if not is_missing and mod_name not in modality_specific_features:
                is_missing = True
            
            if is_missing:
                modalities_to_impute.append(mod_name)
        
        # Training strategy: Always impute at least one modality during training for self-supervised learning
        # This ensures VAE loss is always computed during training
        if self.training and len(all_modality_names) > 1:
            # If no modalities are missing, randomly select one to impute
            if len(modalities_to_impute) == 0:
                import random
                mod_to_impute = random.choice(all_modality_names)
                modalities_to_impute.append(mod_to_impute)
                # Ensure we have actual features stored for this modality (for reconstruction loss)
                if mod_to_impute not in actual_features and mod_to_impute in modality_specific_features:
                    actual_features[mod_to_impute] = modality_specific_features[mod_to_impute].clone()
            # Also ensure we always have at least one imputation per batch (even if some are already missing)
            # This helps maintain consistent VAE loss throughout training
            elif len(modalities_to_impute) == 1 and len(all_modality_names) == 2:
                # For 2 modalities, if one is missing, we can still impute the other for self-supervised learning
                # But only do this occasionally to avoid over-training
                import random
                if random.random() < 0.3:  # 30% chance to also impute the other modality
                    other_mod = [m for m in all_modality_names if m not in modalities_to_impute][0]
                    if other_mod in modality_specific_features:
                        modalities_to_impute.append(other_mod)
                        if other_mod not in actual_features:
                            actual_features[other_mod] = modality_specific_features[other_mod].clone()
        
        # Impute all missing modalities
        for mod_name in modalities_to_impute:
            if mod_name in self.imputers:
                # Impute missing modality using PC-VAE
                imputer = self.imputers[mod_name]
                imputed_specific, z_mu, z_logvar = imputer(available_shared, prompt_embeddings)
                
                # Store imputation info for loss computation
                imputation_info['z_mu'].append(z_mu)
                imputation_info['z_logvar'].append(z_logvar)
                imputation_info['imputed_features'][mod_name] = imputed_specific
                
                # Use imputed features (replace any zero features we might have added)
                modality_specific_features[mod_name] = imputed_specific
        
        # ========== STEP 5: Residual Fusion ==========
        # Prepare features for fusion - ensure all have correct batch size
        fusion_features = {}
        for i, mod_name in enumerate(all_modality_names):
            if mod_name in modality_specific_features:
                mod_ft = modality_specific_features[mod_name]
                # Ensure batch size matches
                if mod_ft.shape[0] != batch_size:
                    if mod_ft.shape[0] < batch_size:
                        # Pad with zeros
                        padding = torch.zeros(batch_size - mod_ft.shape[0], mod_ft.shape[1], device=device)
                        mod_ft = torch.cat([mod_ft, padding], dim=0)
                    else:
                        # Truncate
                        mod_ft = mod_ft[:batch_size]
                fusion_features[mod_name] = mod_ft
            else:
                # Still missing - use zeros with correct specific_dim for this modality
                specific_dim = self.specific_dims[i] if i < len(self.specific_dims) else self.config.shared_dim
                fusion_features[mod_name] = torch.zeros(
                    batch_size, 
                    specific_dim,
                    device=device
                )
        
        # Fuse all features
        fused = self.fusion(available_shared, fusion_features, missing_mask)
        
        # ========== STEP 6: Uncertainty-Aware Task Prediction ==========
        output, uncertainty = self.task_head(fused, imputation_info if return_imputation_info else None)
        
        if return_imputation_info:
            if return_actual_features:
                # Also return actual features for reconstruction loss
                # Store actual features before imputation (for self-supervised learning)
                actual_features = {}
                for mod_name in all_modality_names:
                    # Only include features that were extracted (not imputed)
                    # Check if this modality was originally present (not imputed)
                    if mod_name in modality_specific_features:
                        # Check if it was imputed or actual
                        if mod_name not in imputation_info['imputed_features']:
                            # This is an actual feature, not imputed
                            actual_features[mod_name] = modality_specific_features[mod_name]
                return output, imputation_info, actual_features, uncertainty
            return output, imputation_info, uncertainty
        return output, uncertainty


def get_configs(dataset_name: str):
    """Get dataset and model configs for a dataset"""
    configs = {
        'mmimdb': (MMIMDB_CONFIG, MMIMDB_MODEL_CONFIG),
        'avmnist': (AVMNIST_CONFIG, AVMNIST_MODEL_CONFIG),
        'brats': (BRATS_CONFIG, BRATS_MODEL_CONFIG),
    }
    return configs[dataset_name.lower()]


def collate_fn_missing_modalities(batch):
    """
    Custom collate function to handle missing modalities (None values)
    """
    # Separate different types of data
    result = {}
    
    # Get all keys from first sample
    keys = batch[0].keys()
    
    for key in keys:
        if key == 'missing_mask':
            # Missing mask is a dict, collect all
            result[key] = [sample[key] for sample in batch]
        elif key == 'modalities':
            # Modalities list
            result[key] = batch[0][key]  # Same for all samples
        else:
            # Collect all values (including None)
            values = [sample[key] for sample in batch]
            
            # Check if all are None
            if all(v is None for v in values):
                result[key] = None
            # Check if all are tensors and can be stacked
            elif all(isinstance(v, torch.Tensor) for v in values if v is not None):
                # Try to stack all tensors (including None handling)
                valid_values = [v for v in values if v is not None]
                if len(valid_values) == len(values):
                    # All present - stack normally
                    try:
                        result[key] = torch.stack(valid_values)
                    except:
                        # Shapes don't match - return as list
                        result[key] = values
                else:
                    # Some None - return as list, model will handle
                    result[key] = values
            elif all(isinstance(v, (int, float)) for v in values if v is not None):
                # All numeric - convert to tensor
                result[key] = torch.tensor([v if v is not None else 0 for v in values])
            else:
                # Mixed types - return as list
                result[key] = values
    
    return result


def create_dataloader(dataset_config: DatasetConfig, training_config: TrainingConfig, split: str = 'train'):
    """Create dataloader for a dataset"""
    dataset_config.split = split
    
    # Filter out 'name' and None values, keep only relevant parameters
    dataset_name = dataset_config.name
    kwargs = {k: v for k, v in dataset_config.__dict__.items() 
              if v is not None and k != 'name'}
    
    # Ensure root is passed for path resolution
    if 'root' not in kwargs and dataset_config.root:
        kwargs['root'] = dataset_config.root
    
    dataset = get_dataset(dataset_name, **kwargs)
    
    dataloader = DataLoader(
        dataset,
        batch_size=training_config.batch_size,
        shuffle=(split == 'train'),
        num_workers=training_config.num_workers,
        pin_memory=training_config.pin_memory,
        drop_last=(split == 'train'),
        collate_fn=collate_fn_missing_modalities
    )
    
    return dataloader


def compute_loss(model, batch, training_config: TrainingConfig, device):
    """
    Compute total loss including:
    - Task loss (classification/segmentation/regression)
    - VAE loss (reconstruction + KL divergence)
    - Prompt regularization loss
    """
    # Forward pass with imputation info and actual features for reconstruction loss
    forward_result = model(batch, return_imputation_info=True, return_actual_features=True)
    if len(forward_result) == 4:
        output, imputation_info, actual_features, uncertainty = forward_result
    elif len(forward_result) == 3:
        if isinstance(forward_result[2], dict):
            output, imputation_info, actual_features = forward_result
            uncertainty = None
        else:
            output, imputation_info, uncertainty = forward_result
            actual_features = {}
    else:
        output, imputation_info = forward_result
        actual_features = {}
        uncertainty = None
    
    # ========== TASK LOSS ==========
    if model.config.task_type == 'classification':
        labels = batch.get('label', None)
        if labels is None:
            task_loss = torch.tensor(0.0).to(device)
        else:
            if isinstance(labels, torch.Tensor):
                labels = labels.to(device)
            else:
                labels = torch.tensor(labels).to(device)
            
            # Check if multi-label (MM-IMDb has multiple genres)
            if len(labels.shape) > 1 and labels.shape[1] > 1:
                # Multi-label classification - use BCE with logits
                # Clamp output to prevent extreme values
                output_clamped = torch.clamp(output, min=-10, max=10)
                task_loss = nn.BCEWithLogitsLoss()(output_clamped, labels.float())
            else:
                # Single-label classification
                if len(labels.shape) > 1:
                    labels = labels.squeeze()
                # Clamp output logits to prevent extreme values
                output_clamped = torch.clamp(output, min=-10, max=10)
                task_loss = nn.CrossEntropyLoss()(output_clamped, labels.long())
            
            # Ensure task loss is finite
            if not torch.isfinite(task_loss):
                task_loss = torch.tensor(0.0).to(device)
    elif model.config.task_type == 'segmentation':
        # Dice loss for segmentation
        pred = torch.sigmoid(output)
        target = batch['label'].to(device)
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        task_loss = 1 - (2 * intersection / (union + 1e-8))
    else:
        task_loss = nn.MSELoss()(output, batch['label'].to(device))
    
    # ========== VAE LOSS ==========
    # VAE loss = Reconstruction loss + KL divergence
    vae_reconstruction_loss = torch.tensor(0.0).to(device)
    vae_kl_loss = torch.tensor(0.0).to(device)
    
    if len(imputation_info['z_mu']) > 0:
        # KL divergence: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        # This encourages the latent distribution to be close to N(0,1)
        # Clamp logvar to prevent numerical instability
        for z_mu, z_logvar in zip(imputation_info['z_mu'], imputation_info['z_logvar']):
            # Clamp logvar to reasonable range to prevent NaN
            z_logvar = torch.clamp(z_logvar, min=-10, max=10)
            kl = -0.5 * torch.sum(1 + z_logvar - z_mu.pow(2) - z_logvar.exp(), dim=1)
            kl = torch.clamp(kl, min=-1e6, max=1e6)  # Clamp KL to prevent extreme values
            vae_kl_loss += kl.mean()
        
        if len(imputation_info['z_mu']) > 0:
            vae_kl_loss = vae_kl_loss / len(imputation_info['z_mu'])
            # Ensure KL loss is finite and has a minimum value
            if not torch.isfinite(vae_kl_loss):
                vae_kl_loss = torch.tensor(1e-6).to(device)
            # Prevent loss from going to zero (minimum threshold for regularization)
            vae_kl_loss = torch.clamp(vae_kl_loss, min=1e-6, max=1e6)
        else:
            vae_kl_loss = torch.tensor(0.0).to(device)
        
        # Reconstruction loss: Self-supervised learning approach
        # Compare imputed features with actual features when available
        # This encourages the VAE to learn meaningful imputations
        mse_loss = nn.MSELoss()
        for mod_name, imputed_ft in imputation_info['imputed_features'].items():
            # Check if we have actual features for this modality
            if mod_name in actual_features and actual_features[mod_name] is not None:
                # Self-supervised: compare imputed to actual features
                actual_ft = actual_features[mod_name]
                
                # Align batch sizes and feature dimensions
                min_batch = min(imputed_ft.shape[0], actual_ft.shape[0])
                imputed_aligned = imputed_ft[:min_batch]
                actual_aligned = actual_ft[:min_batch]
                
                # Align feature dimensions if needed
                if imputed_aligned.shape[1] != actual_aligned.shape[1]:
                    min_dim = min(imputed_aligned.shape[1], actual_aligned.shape[1])
                    imputed_aligned = imputed_aligned[:, :min_dim]
                    actual_aligned = actual_aligned[:, :min_dim]
                
                # MSE loss between imputed and actual features
                recon_loss = mse_loss(imputed_aligned, actual_aligned)
            else:
                # No actual features available: use L2 regularization
                # Encourage imputed features to be reasonable (not too extreme)
                imputed_ft = torch.clamp(imputed_ft, min=-10, max=10)
                # L2 regularization to prevent extreme values (scaled down)
                recon_loss = torch.mean(imputed_ft.pow(2)) * 0.1
            
            recon_loss = torch.clamp(recon_loss, min=1e-6, max=1e6)  # Clamp with minimum to prevent zero
            vae_reconstruction_loss += recon_loss
        
        if len(imputation_info['imputed_features']) > 0:
            vae_reconstruction_loss = vae_reconstruction_loss / len(imputation_info['imputed_features'])
            # Ensure reconstruction loss is finite and has a minimum value
            if not torch.isfinite(vae_reconstruction_loss):
                vae_reconstruction_loss = torch.tensor(1e-6).to(device)
            # Prevent loss from going to zero (minimum threshold)
            vae_reconstruction_loss = torch.clamp(vae_reconstruction_loss, min=1e-6, max=1e6)
        else:
            vae_reconstruction_loss = torch.tensor(0.0).to(device)
    
    vae_loss = vae_reconstruction_loss + training_config.kl_weight * vae_kl_loss
    # Ensure VAE loss is finite
    if not torch.isfinite(vae_loss):
        vae_loss = torch.tensor(0.0).to(device)
    
    # ========== PROMPT REGULARIZATION LOSS ==========
    # L2 regularization on prompts to prevent them from growing too large
    prompt_loss = torch.tensor(0.0).to(device)
    num_prompts = 0
    for pattern_name, prompt in model.prompt_module.prompts.items():
        # Don't clamp before computing loss - we want to see the actual values
        # Only clamp if values are extreme to prevent numerical issues
        if torch.any(torch.abs(prompt) > 100):
            prompt_clamped = torch.clamp(prompt, min=-100, max=100)
        else:
            prompt_clamped = prompt
        prompt_loss += torch.mean(prompt_clamped.pow(2))
        num_prompts += 1
    
    if num_prompts > 0:
        prompt_loss = prompt_loss / num_prompts
        # Ensure prompt loss is finite and has a minimum value
        if not torch.isfinite(prompt_loss):
            prompt_loss = torch.tensor(1e-6).to(device)
        # Prevent loss from going to zero (minimum threshold for regularization)
        prompt_loss = torch.clamp(prompt_loss, min=1e-6, max=1e6)
    else:
        prompt_loss = torch.tensor(0.0).to(device)
    
    # ========== TOTAL LOSS ==========
    # Ensure all losses are finite before combining
    if not torch.isfinite(task_loss):
        task_loss = torch.tensor(0.0).to(device)
    if not torch.isfinite(vae_loss):
        vae_loss = torch.tensor(0.0).to(device)
    if not torch.isfinite(prompt_loss):
        prompt_loss = torch.tensor(0.0).to(device)
    
    total_loss = (
        training_config.task_loss_weight * task_loss +
        training_config.vae_loss_weight * vae_loss +
        training_config.prompt_loss_weight * prompt_loss
    )
    
    # Final check: ensure total loss is finite
    if not torch.isfinite(total_loss):
        total_loss = torch.tensor(0.0).to(device)
    
    return {
        'total': total_loss,
        'task': task_loss,
        'vae': vae_loss,
        'vae_recon': vae_reconstruction_loss,
        'vae_kl': vae_kl_loss,
        'prompt': prompt_loss
    }


def train_epoch(model, dataloader, optimizer, training_config: TrainingConfig, device, epoch: int):
    model.train()
    total_losses = {'total': 0, 'task': 0, 'vae': 0, 'vae_recon': 0, 'vae_kl': 0, 'prompt': 0}
    
    # Gradual missing rate increase
    if training_config.gradual_dropout:
        progress = epoch / training_config.num_epochs
        current_missing_rate = (
            training_config.initial_missing_rate +
            (training_config.final_missing_rate - training_config.initial_missing_rate) * progress
        )
        # Update dataset missing rate
        dataloader.dataset.missing_rate = current_missing_rate
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch_idx, batch in enumerate(pbar):
        # Move batch to device - handle None values and lists
        processed_batch = {}
        for k, v in batch.items():
            if k == 'missing_mask':
                # Keep as list of dicts
                processed_batch[k] = v
            elif k == 'modalities':
                # Keep as is
                processed_batch[k] = v
            elif v is None:
                # Keep None for missing modalities
                processed_batch[k] = None
            elif isinstance(v, list):
                # Handle list of tensors (some might be None)
                # Filter out None and stack if possible
                valid_tensors = [t for t in v if t is not None]
                if len(valid_tensors) > 0:
                    try:
                        processed_batch[k] = torch.stack(valid_tensors).to(device)
                    except:
                        # Shapes don't match, keep as list
                        processed_batch[k] = [t.to(device) if isinstance(t, torch.Tensor) else t for t in valid_tensors]
                else:
                    processed_batch[k] = None
            elif isinstance(v, torch.Tensor):
                processed_batch[k] = v.to(device)
            else:
                processed_batch[k] = v
        
        batch = processed_batch
        
        # Forward and backward
        optimizer.zero_grad()
        losses = compute_loss(model, batch, training_config, device)
        
        # Check for NaN before backward
        if torch.isnan(losses['total']) or not torch.isfinite(losses['total']):
            print(f"Warning: NaN loss detected at batch {batch_idx}, skipping...")
            continue
        
        losses['total'].backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Accumulate losses
        for key in total_losses:
            total_losses[key] += losses[key].item()
        
        # Update progress bar
        if batch_idx % training_config.log_every == 0:
            pbar.set_postfix({
                'loss': f"{losses['total'].item():.4f}",
                'task': f"{losses['task'].item():.4f}",
                'missing_rate': f"{dataloader.dataset.missing_rate:.2f}"
            })
    
    # Average losses
    for key in total_losses:
        total_losses[key] /= len(dataloader)
    
    return total_losses


def validate(model, dataloader, training_config: TrainingConfig, device):
    model.eval()
    total_losses = {'total': 0, 'task': 0, 'vae': 0, 'vae_recon': 0, 'vae_kl': 0, 'prompt': 0}
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            # Move batch to device - handle None values and lists
            processed_batch = {}
            for k, v in batch.items():
                if k == 'missing_mask':
                    # Keep as list of dicts
                    processed_batch[k] = v
                elif k == 'modalities':
                    # Keep as is
                    processed_batch[k] = v
                elif v is None:
                    # Keep None for missing modalities
                    processed_batch[k] = None
                elif isinstance(v, list):
                    # Handle list of tensors (some might be None)
                    # Filter out None and stack if possible
                    valid_tensors = [t for t in v if t is not None]
                    if len(valid_tensors) > 0:
                        try:
                            processed_batch[k] = torch.stack(valid_tensors).to(device)
                        except:
                            # Shapes don't match, keep as list
                            processed_batch[k] = [t.to(device) if isinstance(t, torch.Tensor) else t for t in valid_tensors]
                    else:
                        processed_batch[k] = None
                elif isinstance(v, torch.Tensor):
                    processed_batch[k] = v.to(device)
                else:
                    processed_batch[k] = v
            
            batch = processed_batch
            
            losses = compute_loss(model, batch, training_config, device)
            
            for key in total_losses:
                if key in losses:
                    total_losses[key] += losses[key].item()
            
            # Compute accuracy for classification
            if model.config.task_type == 'classification':
                # Get model output for predictions
                forward_result = model(batch)
                if isinstance(forward_result, tuple):
                    output, uncertainty = forward_result
                else:
                    output = forward_result
                    uncertainty = None
                labels = batch.get('label', None)
                if labels is not None:
                    if isinstance(labels, torch.Tensor):
                        labels = labels.to(device)
                    else:
                        labels = torch.tensor(labels).to(device)
                    
                    # For multi-label, compute accuracy differently
                    if len(labels.shape) > 1 and labels.shape[1] > 1:
                        # Multi-label: use threshold
                        pred = (torch.sigmoid(output) > 0.5).float()
                        correct += (pred == labels).all(dim=1).sum().item()
                    else:
                        # Single-label
                        pred = output.argmax(dim=1)
                        if len(labels.shape) > 1:
                            labels = labels.squeeze()
                        correct += (pred == labels).sum().item()
                    total += labels.shape[0] if isinstance(labels, torch.Tensor) else len(labels)
    
    for key in total_losses:
        total_losses[key] /= len(dataloader)
    
    accuracy = correct / total if total > 0 else 0.0
    
    return total_losses, accuracy


def save_checkpoint(model, optimizer, scheduler, epoch, losses, checkpoint_dir, is_best=False):
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'losses': losses,
        'config': model.config.__dict__
    }
    
    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
    torch.save(checkpoint, checkpoint_path)
    
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_model.pth')
        torch.save(checkpoint, best_path)
    
    print(f"Saved checkpoint to {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description='Train PAUIS model')
    # Make all arguments optional with sensible defaults
    parser.add_argument('--dataset', type=str, default='mmimdb',
                       choices=['mmimdb', 'avmnist', 'brats'],
                       help='Dataset to train on (default: mmimdb)')
    parser.add_argument('--data_root', type=str, default='../',
                       help='Root directory containing datasets (default: ../)')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size (default: 16)')
    parser.add_argument('--num_epochs', type=int, default=100,
                       help='Number of epochs (default: 100)')
    parser.add_argument('--learning_rate', type=float, default=2e-4,
                       help='Learning rate (default: 2e-4, increased for better convergence)')
    parser.add_argument('--missing_rate', type=float, default=0.3,
                       help='Missing modality rate (default: 0.3)')
    parser.add_argument('--missing_pattern', type=str, default='MCAR',
                       choices=['MCAR', 'MNAR'],
                       help='Missing pattern (default: MCAR)')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                       help='Directory to save checkpoints (default: ./checkpoints)')
    parser.add_argument('--resume_from', type=str, default=None,
                       help='Resume training from checkpoint (default: None)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use (default: cuda if available, else cpu)')
    
    args = parser.parse_args()
    
    # Get configs
    dataset_config, model_config = get_configs(args.dataset)
    
    # Update dataset config with args
    dataset_config.root = args.data_root
    dataset_config.missing_rate = args.missing_rate
    dataset_config.missing_pattern = args.missing_pattern
    
    # Create training config
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # Create dataloaders
    print(f"Loading {args.dataset} dataset...")
    train_loader = create_dataloader(dataset_config, training_config, split='train')
    
    # Create validation loader if possible
    val_loader = None
    try:
        val_loader = create_dataloader(dataset_config, training_config, split='val')
    except:
        print("No validation set available, skipping validation")
    
    # Create model
    print("Creating PAUIS model...")
    model = PAUISModel(model_config)
    model = model.to(args.device)
    
    # Create optimizer with improved settings
    optimizer = optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
        betas=(0.9, 0.999),  # Standard AdamW betas
        eps=1e-8
    )
    
    # Learning rate scheduler (cosine annealing with warm restarts)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=training_config.num_epochs,
        eta_min=1e-6  # Minimum learning rate
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_loss = float('inf')
    
    if args.resume_from:
        print(f"Resuming from {args.resume_from}")
        checkpoint = torch.load(args.resume_from, map_location=args.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['losses']['total']
        # Restore scheduler state if available
        if 'scheduler_state_dict' in checkpoint:
            try:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            except:
                print("Warning: Could not load scheduler state, using default")
    
    # Training loop
    print("Starting training...")
    print(f"Initial learning rate: {optimizer.param_groups[0]['lr']:.6f}")
    print(f"Loss weights - Task: {training_config.task_loss_weight}, VAE: {training_config.vae_loss_weight}, "
          f"Prompt: {training_config.prompt_loss_weight}, KL: {training_config.kl_weight}")
    
    for epoch in range(start_epoch, training_config.num_epochs):
        # Train
        train_losses = train_epoch(model, train_loader, optimizer, training_config, args.device, epoch)
        
        print(f"\nEpoch {epoch} - Train Loss: {train_losses['total']:.4f} "
              f"(Task: {train_losses['task']:.4f}, VAE: {train_losses['vae']:.4f} "
              f"[Recon: {train_losses.get('vae_recon', 0):.4f}, KL: {train_losses.get('vae_kl', 0):.4f}], "
              f"Prompt: {train_losses['prompt']:.4f})")
        
        # Validate
        if val_loader is not None:
            val_losses, val_accuracy = validate(model, val_loader, training_config, args.device)
            print(f"Epoch {epoch} - Val Loss: {val_losses['total']:.4f}, "
                  f"Val Accuracy: {val_accuracy:.4f}")
            
            is_best = val_losses['total'] < best_val_loss
            if is_best:
                best_val_loss = val_losses['total']
        else:
            is_best = False
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save checkpoint
        if (epoch + 1) % training_config.save_every == 0 or is_best:
            save_checkpoint(model, optimizer, scheduler, epoch, train_losses, 
                          training_config.checkpoint_dir, is_best)
        
        # Print learning rate every 10 epochs
        if (epoch + 1) % 10 == 0:
            print(f"Current learning rate: {current_lr:.6f}")
    
    print("Training completed!")


if __name__ == '__main__':
    main()


