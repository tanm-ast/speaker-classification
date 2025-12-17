"""
Conventional machine learning approaches for speaker classification
"""

import torch
import torch.nn as nn
from .base_model import BaseSpeakerModel, FeatureExtractor


class StatisticalFeatureExtractor(FeatureExtractor):
    """Extract statistical features from time series"""
    
    def __init__(self, input_dim: int = 12):
        super().__init__()
        self.input_dim = input_dim
        # Output: mean(12) + std(12) + min(12) + max(12) + median(12) = 60
        self.output_dim = input_dim * 5
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Extract statistical features: mean, std, min, max, median
        
        Args:
            x: (batch, max_len, input_dim)
            lengths: (batch,)
        Returns:
            features: (batch, output_dim)
        """
        batch_size = x.shape[0]
        features = []
        
        for i in range(batch_size):
            # Get actual sequence (remove padding)
            seq = x[i, :lengths[i], :]  # (actual_len, input_dim)
            
            # Compute statistics
            mean_feat = seq.mean(dim=0)  # (input_dim,)
            std_feat = seq.std(dim=0)
            min_feat = seq.min(dim=0)[0]
            max_feat = seq.max(dim=0)[0]
            median_feat = seq.median(dim=0)[0]
            
            # Concatenate all features
            feat = torch.cat([mean_feat, std_feat, min_feat, max_feat, 
                            median_feat])
            features.append(feat)
        
        return torch.stack(features)


class LSTMFeatureExtractor(FeatureExtractor):
    """
    Extract features using LSTM
    Args:
        x: (batch, max_len, input_dim)
        lengths: (batch,)
    Returns:
        features: (batch, output_dim)
        output_dim = hidden_dim * (2 if bidirectional else 1)
    
    """
    
    def __init__(self, input_dim: int = 12, hidden_dim: int = 64,
                 num_layers: int = 2, bidirectional: bool = True):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        self.output_dim = hidden_dim * (2 if bidirectional else 1)
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Extract LSTM features
        
        Args:
            x: (batch, max_len, input_dim)
            lengths: (batch,)
        Returns:
            features: (batch, hidden_dim * num_directions)
        """
        # Pack padded sequence
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # LSTM forward
        packed_output, (hidden, cell) = self.lstm(packed)
        
        # Get last hidden state from all layers
        # hidden: (num_layers * num_directions, batch, hidden_dim)
        if self.bidirectional:
            # Concatenate forward and backward from last layer
            hidden_fwd = hidden[-2, :, :]
            hidden_bwd = hidden[-1, :, :]
            features = torch.cat([hidden_fwd, hidden_bwd], dim=1)
        else:
            features = hidden[-1, :, :]
        
        return features


class Conv1DFeatureExtractor(FeatureExtractor):
    """
    Extract features using 1D CNN
    """
    
    def __init__(self, input_dim: int = 12, channels: list = [32, 64, 128]):
        super().__init__()
        self.input_dim = input_dim
        
        layers = []
        in_channels = input_dim
        
        for out_channels in channels:
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Dropout(0.2)
            ])
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*layers)
        self.output_dim = channels[-1]
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Extract CNN features
        
        Args:
            x: (batch, max_len, input_dim)
            lengths: (batch,)
        Returns:
            features: (batch, output_dim)
        """
        # Transpose for Conv1d: (batch, input_dim, max_len)
        x = x.transpose(1, 2)
        
        # Apply convolutions
        features = self.conv_layers(x)  # (batch, channels, reduced_len)
        
        # Global average pooling
        features = features.mean(dim=2)  # (batch, channels)
        
        return features


class MLPClassifier(nn.Module):
    """
    General MLP classifier head
    """
    
    def __init__(self, input_dim: int, hidden_dims: list, 
                 num_classes: int, dropout: float = 0.3):
        super().__init__()
        
        layers = []
        in_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class ConventionalMLModel(BaseSpeakerModel):
    """
    Conventional ML model combining feature extraction from a specific model 
    and performing classification over extracted features
    """
    
    def __init__(self, 
                 feature_extractor_type: str = 'lstm',
                 num_classes: int = 9,
                 learning_rate: float = 1e-3,
                 weight_decay: float = 1e-4,
                 # Feature extractor params
                 hidden_dim: int = 64,
                 num_lstm_layers: int = 2,
                 bidirectional: bool = True,
                 conv_channels: list = None,
                 # Classifier params
                 mlp_hidden_dims: list = None,
                 dropout: float = 0.3):
        
        super().__init__(
            num_classes=num_classes,
            learning_rate=learning_rate,
            weight_decay=weight_decay
        )
        
        if mlp_hidden_dims is None:
            mlp_hidden_dims = [128, 64]
        if conv_channels is None:
            conv_channels = [32, 64, 128]
        
        # Create feature extractor
        if feature_extractor_type == 'statistical':
            self.feature_extractor = StatisticalFeatureExtractor(input_dim=12)
        elif feature_extractor_type == 'lstm':
            self.feature_extractor = LSTMFeatureExtractor(
                input_dim=12,
                hidden_dim=hidden_dim,
                num_layers=num_lstm_layers,
                bidirectional=bidirectional
            )
        elif feature_extractor_type == 'cnn':
            self.feature_extractor = Conv1DFeatureExtractor(
                input_dim=12,
                channels=conv_channels
            )
        else:
            raise ValueError(f"Unknown feature extractor: {feature_extractor_type}")
        
        # Create classifier
        self.classifier = MLPClassifier(
            input_dim=self.feature_extractor.output_dim,
            hidden_dims=mlp_hidden_dims,
            num_classes=num_classes,
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: (batch, max_len, 12)
            lengths: (batch,)
        Returns:
            logits: (batch, num_classes)
        """
        # Extract features
        features = self.feature_extractor(x, lengths)
        
        # Classify
        logits = self.classifier(features)
        
        return logits


class EnsembleModel(BaseSpeakerModel):
    """
    Ensemble of multiple feature extractors
    """
    
    def __init__(self,
                 num_classes: int = 9,
                 learning_rate: float = 1e-3,
                 weight_decay: float = 1e-4,
                 hidden_dim: int = 64,
                 mlp_hidden_dims: list = None):
        
        super().__init__(
            num_classes=num_classes,
            learning_rate=learning_rate,
            weight_decay=weight_decay
        )
        
        if mlp_hidden_dims is None:
            mlp_hidden_dims = [256, 128]
        
        # Create multiple feature extractors
        self.stat_extractor = StatisticalFeatureExtractor(input_dim=12)
        self.lstm_extractor = LSTMFeatureExtractor(
            input_dim=12, hidden_dim=hidden_dim, num_layers=2, 
            bidirectional=True
        )
        self.cnn_extractor = Conv1DFeatureExtractor(
            input_dim=12, channels=[32, 64, 128]
        )
        
        # Combine feature dimensions
        total_feature_dim = (self.stat_extractor.output_dim + 
                            self.lstm_extractor.output_dim + 
                            self.cnn_extractor.output_dim)
        
        # Classifier
        self.classifier = MLPClassifier(
            input_dim=total_feature_dim,
            hidden_dims=mlp_hidden_dims,
            num_classes=num_classes,
            dropout=0.3
        )
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Forward pass combining all features"""
        # Extract features from all extractors
        stat_feat = self.stat_extractor(x, lengths)
        lstm_feat = self.lstm_extractor(x, lengths)
        cnn_feat = self.cnn_extractor(x, lengths)
        
        # Concatenate features
        combined_feat = torch.cat([stat_feat, lstm_feat, cnn_feat], dim=1)
        
        # Classify
        logits = self.classifier(combined_feat)
        
        return logits