"""
Foundation model using MOIRAI pre-trained time series model
Uses MoiraiModule's internal components:
  - in_proj: MultiInSizeLinear (projects input to d_model)
  - encoder: TransformerEncoder (the pretrained transformer)
"""

import torch
import torch.nn as nn
from .base_model import BaseSpeakerModel
import numpy as np
from uni2ts.model.moirai import MoiraiModule


class MoiraiEmbeddingExtractor(nn.Module):
    """
    Extract embeddings using MOIRAI's TransformerEncoder
    
    MOIRAI structure:
      - mask_encoding: Embedding
      - scaler: PackedStdScaler
      - in_proj: MultiInSizeLinear  <-- projects input to d_model
      - encoder: TransformerEncoder  <-- pretrained transformer
      - param_proj: DistrParamProj
    """
    
    def __init__(self, model_size: str = 'small', freeze: bool = True):
        super().__init__()
        self.model_size = model_size
        self.freeze = freeze
        
        # Model configuration
        SIZE_CONFIG = {
            'small': {'d_model': 384},
            'base': {'d_model': 768},
            'large': {'d_model': 1024},
        }
        
        config = SIZE_CONFIG.get(model_size, SIZE_CONFIG['small'])
        self.embedding_dim = config['d_model']
        
        print(f"Loading MOIRAI model: Salesforce/moirai-1.0-R-{model_size}")
        print("This may take a few minutes on first run (downloading model)...")
        
        # Load pretrained MoiraiModule
        self.moirai_module = MoiraiModule.from_pretrained(f"Salesforce/moirai-1.0-R-{model_size}")
        
        print(f"[DEBUG] Loaded MoiraiModule components:")
        for name, child in self.moirai_module.named_children():
            print(f"  {name}: {type(child).__name__}")
        
        if freeze:
            for param in self.moirai_module.parameters():
                param.requires_grad = False
            self.moirai_module.eval()
            print("✓ MOIRAI weights frozen (transfer learning mode)")
        else:
            print("⚠ MOIRAI weights unfrozen (fine-tuning mode)")
        
        print(f"✓ Loaded MOIRAI-{model_size} model")
        print(f"  Embedding dimension: {self.embedding_dim}")
        print(f"  Parameters: ~{self._count_parameters():.1f}M")
        
        # Our own input projection: 12 LPC features -> d_model
        # (MOIRAI's in_proj expects specific input format, so we use our own)
        self.input_proj = nn.Linear(12, self.embedding_dim)
    
    def _count_parameters(self) -> float:
        """Count total parameters in millions"""
        return sum(p.numel() for p in self.moirai_module.parameters()) / 1e6
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Extract embeddings using MOIRAI's TransformerEncoder
        
        Flow:
        1. Input: (batch, seq_len, 12) LPC coefficients
        2. Project: (batch, seq_len, 12) -> (batch, seq_len, 384) via input_proj
        3. Encode: (batch, seq_len, 384) -> (batch, seq_len, 384) via MOIRAI encoder
        4. Pool: (batch, seq_len, 384) -> (batch, 384) via mean pooling
        
        Args:
            x: (batch, max_len, 12) - LPC coefficients
            lengths: (batch,) - actual sequence lengths
        Returns:
            embeddings: (batch, embedding_dim)
        """
        batch_size = x.shape[0]
        device = x.device
        
        embeddings = []
        
        for i in range(batch_size):
            seq_len = int(lengths[i].item())
            seq = x[i, :seq_len, :]  # (seq_len, 12)
            
            # Step 1: Project input to MOIRAI's dimension
            seq_proj = self.input_proj(seq)  # (seq_len, 384)
            seq_proj = seq_proj.unsqueeze(0)  # (1, seq_len, 384)
            
            with torch.set_grad_enabled(not self.freeze):
                # Step 2: Pass through MOIRAI's TransformerEncoder
                enc_out = self.moirai_module.encoder(seq_proj)  # (1, seq_len, 384)
                
                # Step 3: Mean pool over sequence dimension
                embedding = enc_out.mean(dim=1)  # (1, 384)
                
                embeddings.append(embedding.squeeze(0))  # (384,)
        
        return torch.stack(embeddings)  # (batch, 384)


class FoundationModelClassifier(BaseSpeakerModel):
    """
    Speaker classification using MOIRAI foundation model embeddings
    """
    
    def __init__(self,
                 num_classes: int = 9,
                 learning_rate: float = 1e-3,
                 weight_decay: float = 1e-4,
                 moirai_size: str = 'small',
                 freeze_foundation: bool = True,
                 classifier_hidden_dims: list = None,
                 dropout: float = 0.3):
        
        super().__init__(
            num_classes=num_classes,
            learning_rate=learning_rate,
            weight_decay=weight_decay
        )
        
        if classifier_hidden_dims is None:
            classifier_hidden_dims = [512, 256]
        
        # MOIRAI embedding extractor
        self.embedding_extractor = MoiraiEmbeddingExtractor(
            model_size=moirai_size,
            freeze=freeze_foundation
        )
        
        # Classifier
        embedding_dim = self.embedding_extractor.embedding_dim
        
        layers = []
        in_dim = embedding_dim
        
        for hidden_dim in classifier_hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, num_classes))
        self.classifier = nn.Sequential(*layers)
        
        print(f"\n{'='*60}")
        print(f"MOIRAI CLASSIFIER")
        print(f"{'='*60}")
        print(f"Embedding dim: {embedding_dim}")
        print(f"Classifier: {embedding_dim} → {' → '.join(map(str, classifier_hidden_dims))} → {num_classes}")
        print(f"{'='*60}\n")
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embeddings = self.embedding_extractor(x, lengths)
        return self.classifier(embeddings)


class HybridModel(BaseSpeakerModel):
    """Hybrid: MOIRAI + Statistical features"""
    
    def __init__(self,
                 num_classes: int = 9,
                 learning_rate: float = 1e-3,
                 weight_decay: float = 1e-4,
                 moirai_size: str = 'small',
                 freeze_foundation: bool = True,
                 classifier_hidden_dims: list = None,
                 dropout: float = 0.3):
        
        super().__init__(
            num_classes=num_classes,
            learning_rate=learning_rate,
            weight_decay=weight_decay
        )
        
        if classifier_hidden_dims is None:
            classifier_hidden_dims = [512, 256, 128]
        
        self.moirai_extractor = MoiraiEmbeddingExtractor(
            model_size=moirai_size,
            freeze=freeze_foundation
        )
        
        from .conventional_ml import StatisticalFeatureExtractor
        self.stat_extractor = StatisticalFeatureExtractor(input_dim=12)
        
        total_dim = self.moirai_extractor.embedding_dim + self.stat_extractor.output_dim
        
        layers = []
        in_dim = total_dim
        for hidden_dim in classifier_hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.classifier = nn.Sequential(*layers)
        
        print(f"✓ Hybrid: MOIRAI ({self.moirai_extractor.embedding_dim}) + Stats ({self.stat_extractor.output_dim})")
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        moirai_feat = self.moirai_extractor(x, lengths)
        stat_feat = self.stat_extractor(x, lengths)
        combined = torch.cat([moirai_feat, stat_feat], dim=1)
        return self.classifier(combined)