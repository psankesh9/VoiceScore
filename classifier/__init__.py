"""
Character Importance Classifier

A research-grade BERT-based classifier for predicting character importance
in narrative text. Demonstrates training models from scratch with proper
experimental design and statistical evaluation.
"""

__version__ = "1.0.0"
__author__ = "VoiceScore Team"

# Expose main classes for easy imports
from .model import CharacterImportanceClassifier, create_model
from .inference import CharacterImportancePredictor
from .dataset import CharacterImportanceDataset, create_dataloaders
from .train import Trainer
from .evaluate import evaluate_model, compute_metrics

__all__ = [
    'CharacterImportanceClassifier',
    'create_model',
    'CharacterImportancePredictor',
    'CharacterImportanceDataset',
    'create_dataloaders',
    'Trainer',
    'evaluate_model',
    'compute_metrics',
]
