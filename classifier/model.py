"""
BERT-based Character Importance Classifier Model

Multi-modal architecture combining BERT text features with numeric features
for character importance prediction.
"""

import torch
import torch.nn as nn
from transformers import BertModel, BertConfig, AutoModel
from typing import Dict, Optional
import logging

import config as classifier_config

logger = logging.getLogger(__name__)


class CharacterImportanceClassifier(nn.Module):
    """
    Multi-modal classifier for character importance prediction

    Architecture:
        1. BERT encoder for text context
        2. MLP for numeric features
        3. Fusion layer combining both modalities
        4. Classification/regression head
    """

    def __init__(
        self,
        model_name: str = None,
        num_labels: int = None,
        num_numeric_features: int = None,
        hidden_size: int = None,
        dropout: float = None,
        task_type: str = None,
        freeze_bert: bool = False
    ):
        """
        Initialize model

        Args:
            model_name: Pre-trained model name (e.g., "bert-base-uncased")
            num_labels: Number of output labels (3 for low/med/high)
            num_numeric_features: Number of numeric input features
            hidden_size: Hidden size for fusion layers
            dropout: Dropout rate
            task_type: "classification" or "regression"
            freeze_bert: Whether to freeze BERT parameters
        """
        super().__init__()

        # Configuration
        self.model_name = model_name or classifier_config.MODEL_NAME
        self.num_labels = num_labels or classifier_config.NUM_LABELS
        self.num_numeric_features = num_numeric_features or len(classifier_config.FEATURES)
        self.hidden_size = hidden_size or classifier_config.HIDDEN_SIZE
        self.dropout_rate = dropout or classifier_config.DROPOUT_RATE
        self.task_type = task_type or classifier_config.TASK_TYPE

        logger.info(f"Initializing model: {self.model_name}")

        # Load pre-trained BERT
        self.bert = AutoModel.from_pretrained(self.model_name)
        self.bert_hidden_size = self.bert.config.hidden_size

        # Optionally freeze BERT
        if freeze_bert:
            logger.info("Freezing BERT parameters")
            for param in self.bert.parameters():
                param.requires_grad = False

        # Numeric feature encoder
        self.numeric_encoder = nn.Sequential(
            nn.Linear(self.num_numeric_features, 128),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
        )

        # Fusion layer
        fusion_input_size = self.bert_hidden_size + 64  # BERT + numeric
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_size, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
        )

        # Classification/regression head
        if self.task_type == "classification":
            self.classifier = nn.Linear(self.hidden_size // 2, self.num_labels)
        else:  # regression
            self.regressor = nn.Linear(self.hidden_size // 2, 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights for non-BERT layers"""
        for module in [self.numeric_encoder, self.fusion]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    layer.weight.data.normal_(mean=0.0, std=0.02)
                    if layer.bias is not None:
                        layer.bias.data.zero_()

        # Initialize classifier/regressor
        if hasattr(self, 'classifier'):
            self.classifier.weight.data.normal_(mean=0.0, std=0.02)
            self.classifier.bias.data.zero_()
        if hasattr(self, 'regressor'):
            self.regressor.weight.data.normal_(mean=0.0, std=0.02)
            self.regressor.bias.data.zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        numeric_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass

        Args:
            input_ids: (batch_size, seq_len) - Tokenized text
            attention_mask: (batch_size, seq_len) - Attention mask
            numeric_features: (batch_size, num_features) - Numeric features

        Returns:
            Logits: (batch_size, num_labels) for classification
                    (batch_size, 1) for regression
        """
        # Encode text with BERT
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Get [CLS] token representation (batch_size, hidden_size)
        text_features = bert_outputs.last_hidden_state[:, 0, :]

        # Encode numeric features
        numeric_encoded = self.numeric_encoder(numeric_features)

        # Fuse modalities
        combined = torch.cat([text_features, numeric_encoded], dim=1)
        fused = self.fusion(combined)

        # Classification or regression
        if self.task_type == "classification":
            logits = self.classifier(fused)
        else:
            logits = self.regressor(fused)

        return logits

    def get_text_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Extract text features only (for analysis)"""
        with torch.no_grad():
            bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            return bert_outputs.last_hidden_state[:, 0, :]

    def get_numeric_features(self, numeric_features: torch.Tensor) -> torch.Tensor:
        """Extract encoded numeric features (for analysis)"""
        with torch.no_grad():
            return self.numeric_encoder(numeric_features)


class TextOnlyClassifier(nn.Module):
    """
    Text-only baseline model (for ablation studies)

    Only uses BERT without numeric features
    """

    def __init__(
        self,
        model_name: str = None,
        num_labels: int = None,
        dropout: float = None,
        task_type: str = None
    ):
        super().__init__()

        self.model_name = model_name or classifier_config.MODEL_NAME
        self.num_labels = num_labels or classifier_config.NUM_LABELS
        self.dropout_rate = dropout or classifier_config.DROPOUT_RATE
        self.task_type = task_type or classifier_config.TASK_TYPE

        # BERT encoder
        self.bert = AutoModel.from_pretrained(self.model_name)
        self.bert_hidden_size = self.bert.config.hidden_size

        # Dropout
        self.dropout = nn.Dropout(self.dropout_rate)

        # Head
        if self.task_type == "classification":
            self.classifier = nn.Linear(self.bert_hidden_size, self.num_labels)
        else:
            self.regressor = nn.Linear(self.bert_hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        numeric_features: torch.Tensor = None  # Ignored
    ) -> torch.Tensor:
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = bert_outputs.last_hidden_state[:, 0, :]
        pooled = self.dropout(pooled)

        if self.task_type == "classification":
            return self.classifier(pooled)
        else:
            return self.regressor(pooled)


class NumericOnlyClassifier(nn.Module):
    """
    Numeric-only baseline model (for ablation studies)

    Only uses numeric features without text
    """

    def __init__(
        self,
        num_numeric_features: int = None,
        num_labels: int = None,
        hidden_size: int = 256,
        dropout: float = None,
        task_type: str = None
    ):
        super().__init__()

        self.num_numeric_features = num_numeric_features or len(classifier_config.FEATURES)
        self.num_labels = num_labels or classifier_config.NUM_LABELS
        self.dropout_rate = dropout or classifier_config.DROPOUT_RATE
        self.task_type = task_type or classifier_config.TASK_TYPE

        # MLP
        self.encoder = nn.Sequential(
            nn.Linear(self.num_numeric_features, hidden_size),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
        )

        # Head
        if self.task_type == "classification":
            self.classifier = nn.Linear(hidden_size // 4, self.num_labels)
        else:
            self.regressor = nn.Linear(hidden_size // 4, 1)

    def forward(
        self,
        input_ids: torch.Tensor = None,  # Ignored
        attention_mask: torch.Tensor = None,  # Ignored
        numeric_features: torch.Tensor = None
    ) -> torch.Tensor:
        features = self.encoder(numeric_features)

        if self.task_type == "classification":
            return self.classifier(features)
        else:
            return self.regressor(features)


def create_model(model_type: str = "multimodal", **kwargs) -> nn.Module:
    """
    Factory function to create models

    Args:
        model_type: "multimodal", "text_only", or "numeric_only"
        **kwargs: Additional arguments for model constructor

    Returns:
        Initialized model
    """
    if model_type == "multimodal":
        return CharacterImportanceClassifier(**kwargs)
    elif model_type == "text_only":
        return TextOnlyClassifier(**kwargs)
    elif model_type == "numeric_only":
        return NumericOnlyClassifier(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count trainable and total parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable
    }


if __name__ == "__main__":
    # Test model creation
    print("Testing model...")

    model = CharacterImportanceClassifier()
    print(f"\nModel: {model.__class__.__name__}")

    # Count parameters
    param_counts = count_parameters(model)
    print(f"\nParameters:")
    print(f"  Total: {param_counts['total']:,}")
    print(f"  Trainable: {param_counts['trainable']:,}")
    print(f"  Frozen: {param_counts['frozen']:,}")

    # Test forward pass
    batch_size = 4
    seq_len = 128
    num_features = len(classifier_config.FEATURES)

    dummy_input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    dummy_attention_mask = torch.ones(batch_size, seq_len)
    dummy_numeric = torch.randn(batch_size, num_features)

    with torch.no_grad():
        output = model(dummy_input_ids, dummy_attention_mask, dummy_numeric)

    print(f"\nOutput shape: {output.shape}")
    print("✓ Model working correctly!")
