"""
PAUIS Core Components
- Shared-Specific Encoders (from ShaSpec)
- Prompt Module (from Missing-Aware Prompts)
- PC-VAE Imputer (from SMIL + prompt conditioning)
- Residual Fusion
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SharedSpecificEncoder(nn.Module):
    """
    Shared-Specific Encoder for a single modality
    Extracts both shared (common) and specific (modality-unique) features
    Inspired by ShaSpec architecture
    """
    def __init__(self, input_dim, shared_dim, specific_dim, hidden_dim=256):
        super().__init__()
        self.shared_dim = shared_dim
        self.specific_dim = specific_dim
        
        # Shared encoder - extracts common features
        self.shared_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, shared_dim)
        )
        
        # Specific encoder - extracts modality-specific features
        self.specific_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, specific_dim)
        )
        
        # Initialize weights to prevent extreme values
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
    
    def forward(self, x):
        """
        Args:
            x: Input features [batch_size, input_dim]
        Returns:
            shared_ft: Shared features [batch_size, shared_dim]
            specific_ft: Specific features [batch_size, specific_dim]
        """
        shared_ft = self.shared_encoder(x)
        specific_ft = self.specific_encoder(x)
        return shared_ft, specific_ft


class PromptModule(nn.Module):
    """
    Missing-Aware Prompt Module
    Selects and injects prompts based on missing modality patterns
    Inspired by Missing-Aware Prompts (Lee et al., CVPR 2023)
    """
    def __init__(self, num_modalities, prompt_length, prompt_dim, prompt_type='attention'):
        super().__init__()
        self.num_modalities = num_modalities
        self.prompt_length = prompt_length
        self.prompt_dim = prompt_dim
        self.prompt_type = prompt_type  # 'input' or 'attention'
        
        # Generate all possible missing patterns
        # For 2 modalities: complete, missing_0, missing_1, missing_both
        # For N modalities: 2^N patterns
        num_patterns = 2 ** num_modalities
        
        # Learnable prompts for each missing pattern
        self.prompts = nn.ParameterDict()
        for i in range(num_patterns):
            pattern_name = self._pattern_to_name(i, num_modalities)
            if prompt_type == 'attention':
                # For attention: split into K and V prompts
                # Initialize with small random values (not too small to avoid zero loss)
                self.prompts[pattern_name] = nn.Parameter(
                    torch.randn(prompt_length, prompt_dim * 2) * 0.1
                )
            else:
                # For input: single prompt
                # Initialize with small random values (not too small to avoid zero loss)
                self.prompts[pattern_name] = nn.Parameter(
                    torch.randn(prompt_length, prompt_dim) * 0.1
                )
    
    def _pattern_to_name(self, pattern_idx, num_modalities):
        """Convert pattern index to readable name"""
        binary = format(pattern_idx, f'0{num_modalities}b')
        missing = [i for i, bit in enumerate(binary) if bit == '0']
        if len(missing) == 0:
            return 'complete'
        elif len(missing) == num_modalities:
            return 'all_missing'
        else:
            return f'missing_{"_".join(map(str, missing))}'
    
    def select_prompt(self, missing_mask):
        """
        Select prompt based on missing pattern
        Args:
            missing_mask: List of dicts or tensor indicating which modalities are missing
                          e.g., [{'image': False, 'text': True}, ...]
        Returns:
            prompts: Selected prompts [batch_size, prompt_length, prompt_dim]
        """
        batch_size = len(missing_mask) if isinstance(missing_mask, list) else missing_mask.shape[0]
        device = next(self.parameters()).device
        
        selected_prompts = []
        
        for i in range(batch_size):
            if isinstance(missing_mask, list):
                mask_dict = missing_mask[i] if i < len(missing_mask) else {}
                # Convert dict to pattern index
                # missing_mask format: {'image': True means image is MISSING, False means present}
                pattern_idx = 0
                for mod_idx in range(self.num_modalities):
                    mod_name = ['image', 'text', 'audio', 't1', 't1ce', 't2', 'flair'][mod_idx]
                    # If modality not in dict or False, it's present (not missing)
                    if mod_name not in mask_dict or not mask_dict.get(mod_name, False):
                        # Modality is present (not missing) - add to pattern
                        pattern_idx += 2 ** mod_idx
            else:
                # Assume tensor format: [batch_size, num_modalities] where 1 = present, 0 = missing
                if i < missing_mask.shape[0]:
                    pattern_idx = int(missing_mask[i].sum().item())
                else:
                    pattern_idx = 0
            
            pattern_name = self._pattern_to_name(pattern_idx, self.num_modalities)
            prompt = self.prompts[pattern_name]
            
            # Expand to batch dimension
            if len(prompt.shape) == 2:
                prompt = prompt.unsqueeze(0)  # [1, prompt_length, prompt_dim]
            selected_prompts.append(prompt)
        
        # Stack prompts
        prompts = torch.cat(selected_prompts, dim=0)  # [batch_size, prompt_length, prompt_dim]
        return prompts
    
    def inject_prompts(self, x, prompts, layer_idx=0):
        """
        Inject prompts into features
        Args:
            x: Input features [batch_size, seq_len, dim]
            prompts: Prompt vectors [batch_size, prompt_length, prompt_dim]
        Returns:
            x_augmented: Features with prompts injected
        """
        if self.prompt_type == 'input':
            # Input-level injection: concatenate prompts at the beginning
            x_augmented = torch.cat([prompts, x], dim=1)
        else:
            # Attention-level injection: modify attention mechanism
            # For simplicity, we'll use input-level here
            # In full implementation, this would modify K and V in attention
            x_augmented = torch.cat([prompts, x], dim=1)
        
        return x_augmented


class PromptConditionedVAE(nn.Module):
    """
    Prompt-Conditioned Conditional VAE (PC-VAE)
    Imputes missing modality features with uncertainty quantification
    Combines SMIL's inference network with prompt conditioning
    """
    def __init__(self, shared_dim, specific_dim, prompt_dim, latent_dim, hidden_dim=256):
        super().__init__()
        self.latent_dim = latent_dim
        self.shared_dim = shared_dim
        self.specific_dim = specific_dim
        
        # Encoder: available features + prompts → latent distribution
        # Input: concatenated shared features from available modalities + prompt embeddings
        encoder_input_dim = shared_dim + prompt_dim  # Can be extended for multi-modal
        self.encoder = nn.Sequential(
            nn.Linear(encoder_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, latent_dim * 2)  # mu and logvar
        )
        
        # Decoder: latent + prompts → missing modality features
        decoder_input_dim = latent_dim + prompt_dim
        self.decoder = nn.Sequential(
            nn.Linear(decoder_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, specific_dim)
        )
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, available_shared_ft, prompt_embeddings):
        """
        Args:
            available_shared_ft: Shared features from available modalities [batch_size, shared_dim]
            prompt_embeddings: Prompt embeddings [batch_size, prompt_dim]
        Returns:
            imputed_specific: Imputed specific features [batch_size, specific_dim]
            z_mu: Latent mean [batch_size, latent_dim]
            z_logvar: Latent log variance [batch_size, latent_dim]
        """
        # Encode: available features + prompts → latent
        encoder_input = torch.cat([available_shared_ft, prompt_embeddings], dim=-1)
        z_params = self.encoder(encoder_input)
        z_mu = z_params[:, :self.latent_dim]
        z_logvar = z_params[:, self.latent_dim:]
        
        # Sample from latent distribution
        z = self.reparameterize(z_mu, z_logvar)
        
        # Decode: latent + prompts → missing features
        decoder_input = torch.cat([z, prompt_embeddings], dim=-1)
        imputed_specific = self.decoder(decoder_input)
        
        return imputed_specific, z_mu, z_logvar


class ResidualFusion(nn.Module):
    """
    Residual Fusion Module
    Combines real and imputed embeddings with residual connections
    """
    def __init__(self, shared_dim, specific_dim, num_modalities, output_dim):
        super().__init__()
        self.shared_dim = shared_dim
        self.specific_dim = specific_dim
        self.num_modalities = num_modalities
        
        # Fusion layer
        total_dim = shared_dim + (specific_dim * num_modalities)
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, shared_ft, modality_features, missing_mask):
        """
        Args:
            shared_ft: Shared features [batch_size, shared_dim]
            modality_features: Dict or list of modality features
                             Each: [batch_size, specific_dim] or None if missing
            missing_mask: Dict or list indicating missing modalities
        Returns:
            fused: Fused features [batch_size, output_dim]
        """
        batch_size = shared_ft.shape[0]
        device = shared_ft.device
        
        # Collect all features
        features = [shared_ft]
        
        # Helper function to align batch size
        def align_batch_size(ft, target_batch_size):
            """
            Ensure a feature tensor has the desired batch size.
            If ft is None, return zeros.
            If batch size mismatches, pad or truncate.
            Always returns a valid tensor (never None).
            """
            if ft is None:
                return torch.zeros(target_batch_size, self.specific_dim, device=device)
            
            if ft.shape[0] != target_batch_size:
                if ft.shape[0] < target_batch_size:
                    # Pad with zeros
                    padding = torch.zeros(target_batch_size - ft.shape[0], ft.shape[1], device=device)
                    ft = torch.cat([ft, padding], dim=0)
                else:
                    # Truncate
                    ft = ft[:target_batch_size]
            
            return ft
            
        # Process each modality
        if isinstance(modality_features, dict):
            for mod_name in sorted(modality_features.keys()):
                mod_ft = modality_features[mod_name]
                mod_ft = align_batch_size(mod_ft, batch_size)
                features.append(mod_ft)
        elif isinstance(modality_features, list):
            for mod_ft in modality_features:
                mod_ft = align_batch_size(mod_ft, batch_size)
                features.append(mod_ft)
        else:
            # Single tensor - assume it's the only modality
            mod_ft = align_batch_size(modality_features, batch_size)
            features.append(mod_ft)
        
        # As an extra safety check, replace any accidental None with zeros
        safe_features = []
        for ft in features:
            if ft is None:
                safe_features.append(torch.zeros(batch_size, self.specific_dim, device=device))
            else:
                safe_features.append(ft)
        
        # Concatenate all features
        fused_input = torch.cat(safe_features, dim=-1)
        
        # Apply fusion
        fused = self.fusion(fused_input)
        
        return fused

