"""
PyTorch Dataset Class for Character Importance Classifier

Handles loading, preprocessing, and batching of character data for training.
"""

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from transformers import BertTokenizer, AutoTokenizer
import logging

import config as classifier_config

logger = logging.getLogger(__name__)


class CharacterImportanceDataset(Dataset):
    """
    PyTorch Dataset for character importance prediction

    Combines numeric features with text context for multi-modal learning.
    """

    def __init__(
        self,
        data_path: Path,
        tokenizer_name: str = None,
        max_length: int = None,
        feature_scaler: StandardScaler = None,
        mode: str = "train",
        task_type: str = None
    ):
        """
        Initialize dataset

        Args:
            data_path: Path to CSV file with character data
            tokenizer_name: Name of tokenizer to use (default: from config)
            max_length: Maximum sequence length (default: from config)
            feature_scaler: Fitted scaler for numeric features (fit on train set)
            mode: "train", "val", or "test"
            task_type: "classification" or "regression"
        """
        self.data_path = data_path
        self.mode = mode
        self.task_type = task_type or classifier_config.TASK_TYPE
        self.max_length = max_length or classifier_config.MAX_LENGTH

        # Load data
        logger.info(f"Loading data from {data_path}")
        self.df = pd.read_csv(data_path)
        logger.info(f"Loaded {len(self.df)} samples")

        # Initialize tokenizer
        tokenizer_name = tokenizer_name or classifier_config.MODEL_NAME
        logger.info(f"Loading tokenizer: {tokenizer_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        # Feature scaler
        self.feature_scaler = feature_scaler
        if self.feature_scaler is None and mode == "train":
            self.feature_scaler = StandardScaler()
            self._fit_scaler()

        # Preprocess features
        self._preprocess_features()

        # Class weights (for training)
        if mode == "train" and classifier_config.USE_CLASS_WEIGHTS:
            self.class_weights = self._compute_class_weights()
        else:
            self.class_weights = None

    def _fit_scaler(self):
        """Fit scaler on numeric features"""
        feature_cols = [f for f in classifier_config.FEATURES if f in self.df.columns]
        numeric_data = self.df[feature_cols].values
        self.feature_scaler.fit(numeric_data)
        logger.info("Fitted feature scaler")

    def _preprocess_features(self):
        """Preprocess numeric features"""
        # Get feature columns
        feature_cols = [f for f in classifier_config.FEATURES if f in self.df.columns]

        # Handle missing values
        self.df[feature_cols] = self.df[feature_cols].fillna(0)

        # Scale features
        if self.feature_scaler is not None:
            scaled_features = self.feature_scaler.transform(self.df[feature_cols].values)
            self.df[feature_cols] = scaled_features

        logger.info("Preprocessed features")

    def _compute_class_weights(self) -> torch.Tensor:
        """Compute class weights for imbalanced data"""
        if self.task_type != "classification":
            return None

        # Count samples per class
        class_counts = self.df['importance_class'].value_counts().sort_index()
        total = len(self.df)

        # Inverse frequency weights
        weights = total / (len(class_counts) * class_counts.values)
        weights_tensor = torch.FloatTensor(weights)

        logger.info(f"Class weights: {weights_tensor}")
        return weights_tensor

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample

        Returns:
            Dictionary with:
                - input_ids: Tokenized text
                - attention_mask: Attention mask
                - numeric_features: Scaled numeric features
                - label: Target label (class idx or score)
        """
        row = self.df.iloc[idx]

        # Tokenize text context
        context_text = str(row.get('context_text', ''))
        encoded = self.tokenizer(
            context_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Extract numeric features
        feature_cols = [f for f in classifier_config.FEATURES if f in self.df.columns]
        numeric_features = row[feature_cols].values.astype(np.float32)

        # Get label
        if self.task_type == "classification":
            label = int(row['importance_class'])
        else:  # regression
            label = float(row['importance_score'])

        return {
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            'numeric_features': torch.FloatTensor(numeric_features),
            'label': torch.tensor(label, dtype=torch.long if self.task_type == "classification" else torch.float),
            'character_name': row['character_name'],
        }

    def get_sampler(self) -> Optional[WeightedRandomSampler]:
        """
        Create weighted sampler for imbalanced classes (training only)

        Returns:
            WeightedRandomSampler or None
        """
        if self.mode != "train" or not classifier_config.OVERSAMPLE_MINORITY:
            return None

        if self.task_type != "classification":
            return None

        # Compute sample weights
        class_counts = self.df['importance_class'].value_counts().to_dict()
        sample_weights = [1.0 / class_counts[label] for label in self.df['importance_class']]

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        logger.info("Created weighted sampler for class balancing")
        return sampler


def load_and_split_data(
    data_path: Path,
    train_ratio: float = None,
    val_ratio: float = None,
    test_ratio: float = None,
    random_seed: int = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load data and split into train/val/test sets

    Args:
        data_path: Path to full dataset CSV
        train_ratio: Fraction for training (default: from config)
        val_ratio: Fraction for validation (default: from config)
        test_ratio: Fraction for testing (default: from config)
        random_seed: Random seed for reproducibility

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    train_ratio = train_ratio or classifier_config.TRAIN_RATIO
    val_ratio = val_ratio or classifier_config.VAL_RATIO
    test_ratio = test_ratio or classifier_config.TEST_RATIO
    random_seed = random_seed or classifier_config.RANDOM_SEED

    # Validate ratios
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Train/val/test ratios must sum to 1.0"

    # Load data
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} total samples")

    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        random_state=random_seed,
        stratify=df['importance_class'] if classifier_config.TASK_TYPE == "classification" else None
    )

    # Second split: val vs test
    val_size = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_size),
        random_state=random_seed,
        stratify=temp_df['importance_class'] if classifier_config.TASK_TYPE == "classification" else None
    )

    logger.info(f"Split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

    # Save splits to disk
    output_dir = classifier_config.PROCESSED_DATA_DIR
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    logger.info(f"Saved splits to {output_dir}")

    return train_df, val_df, test_df


def create_dataloaders(
    train_path: Path,
    val_path: Path,
    test_path: Path = None,
    batch_size: int = None,
    num_workers: int = None
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    Create PyTorch DataLoaders for train/val/test sets

    Args:
        train_path: Path to training CSV
        val_path: Path to validation CSV
        test_path: Path to test CSV (optional)
        batch_size: Batch size (default: from config)
        num_workers: Number of workers (default: from config)

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    batch_size = batch_size or classifier_config.BATCH_SIZE
    num_workers = num_workers or classifier_config.NUM_WORKERS

    # Create train dataset and fit scaler
    train_dataset = CharacterImportanceDataset(
        train_path,
        mode="train"
    )

    # Create val dataset (use train scaler)
    val_dataset = CharacterImportanceDataset(
        val_path,
        feature_scaler=train_dataset.feature_scaler,
        mode="val"
    )

    # Create test dataset if provided
    test_dataset = None
    if test_path is not None:
        test_dataset = CharacterImportanceDataset(
            test_path,
            feature_scaler=train_dataset.feature_scaler,
            mode="test"
        )

    # Create samplers
    train_sampler = train_dataset.get_sampler()

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),  # Don't shuffle if using sampler
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

    logger.info(f"Created dataloaders: train={len(train_loader)} batches, "
                f"val={len(val_loader)} batches")

    return train_loader, val_loader, test_loader, train_dataset.feature_scaler


if __name__ == "__main__":
    # Test dataset loading
    print("Testing dataset...")

    # Assuming you have collected data
    data_path = classifier_config.LABELED_DATA_DIR / "character_dataset.csv"

    if not data_path.exists():
        print(f"No data found at {data_path}")
        print("Run data_collector.py first to collect data")
    else:
        # Split data
        train_df, val_df, test_df = load_and_split_data(data_path)

        # Create datasets
        train_path = classifier_config.PROCESSED_DATA_DIR / "train.csv"
        val_path = classifier_config.PROCESSED_DATA_DIR / "val.csv"

        train_loader, val_loader, _, scaler = create_dataloaders(train_path, val_path)

        # Test batch
        batch = next(iter(train_loader))
        print("\nSample batch:")
        print(f"  input_ids shape: {batch['input_ids'].shape}")
        print(f"  attention_mask shape: {batch['attention_mask'].shape}")
        print(f"  numeric_features shape: {batch['numeric_features'].shape}")
        print(f"  labels shape: {batch['label'].shape}")
        print("\n✓ Dataset working correctly!")
