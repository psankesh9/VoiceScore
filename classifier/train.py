"""
Training Script for Character Importance Classifier

Complete training loop with:
- Model training from scratch
- Validation and early stopping
- Experiment tracking (TensorBoard/WandB)
- Model checkpointing
- Statistical analysis
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm
import logging
import json
from typing import Dict, Optional, Tuple
import time

import config as classifier_config
from dataset import create_dataloaders, load_and_split_data
from model import create_model, count_parameters
from evaluate import evaluate_model, compute_metrics, save_results

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(classifier_config.LOGS_DIR / 'training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Set random seed to {seed}")


class Trainer:
    """
    Trainer class for character importance classifier

    Handles full training pipeline from scratch.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        test_loader=None,
        device: str = None,
        experiment_name: str = None
    ):
        """
        Initialize trainer

        Args:
            model: PyTorch model to train
            train_loader: Training dataloader
            val_loader: Validation dataloader
            test_loader: Test dataloader (optional)
            device: Device to use (cuda/cpu)
            experiment_name: Name for this experiment
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device or classifier_config.DEVICE
        self.experiment_name = experiment_name or classifier_config.get_experiment_name()

        # Move model to device
        self.model.to(self.device)
        logger.info(f"Model moved to {self.device}")

        # Setup loss function
        if classifier_config.TASK_TYPE == "classification":
            if classifier_config.USE_CLASS_WEIGHTS:
                class_weights = train_loader.dataset.class_weights
                if class_weights is not None:
                    class_weights = class_weights.to(self.device)
                self.criterion = nn.CrossEntropyLoss(weight=class_weights)
            else:
                self.criterion = nn.CrossEntropyLoss()
        else:  # regression
            self.criterion = nn.MSELoss()

        # Setup optimizer
        self.optimizer = self._create_optimizer()

        # Setup scheduler
        self.scheduler = self._create_scheduler()

        # Mixed precision training
        self.scaler = GradScaler() if classifier_config.USE_AMP else None

        # Experiment tracking
        self.writer = None
        if classifier_config.USE_TENSORBOARD:
            log_dir = classifier_config.LOGS_DIR / self.experiment_name
            self.writer = SummaryWriter(log_dir)
            logger.info(f"TensorBoard logging to {log_dir}")

        # Training state
        self.current_epoch = 0
        self.best_val_metric = float('-inf')
        self.best_epoch = 0
        self.epochs_without_improvement = 0
        self.train_losses = []
        self.val_losses = []
        self.val_metrics = []

    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer"""
        if classifier_config.OPTIMIZER.lower() == "adamw":
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=classifier_config.LEARNING_RATE,
                weight_decay=classifier_config.WEIGHT_DECAY
            )
        elif classifier_config.OPTIMIZER.lower() == "adam":
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=classifier_config.LEARNING_RATE,
                weight_decay=classifier_config.WEIGHT_DECAY
            )
        else:
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=classifier_config.LEARNING_RATE,
                momentum=0.9,
                weight_decay=classifier_config.WEIGHT_DECAY
            )

        logger.info(f"Created optimizer: {classifier_config.OPTIMIZER}")
        return optimizer

    def _create_scheduler(self):
        """Create learning rate scheduler"""
        num_training_steps = len(self.train_loader) * classifier_config.NUM_EPOCHS
        num_warmup_steps = int(num_training_steps * classifier_config.WARMUP_RATIO)

        if classifier_config.SCHEDULER == "linear":
            from transformers import get_linear_schedule_with_warmup
            scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
        elif classifier_config.SCHEDULER == "cosine":
            from transformers import get_cosine_schedule_with_warmup
            scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
        else:  # constant
            scheduler = optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)

        logger.info(f"Created scheduler: {classifier_config.SCHEDULER}")
        return scheduler

    def train_epoch(self) -> float:
        """
        Train for one epoch

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")

        for batch in pbar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            numeric_features = batch['numeric_features'].to(self.device)
            labels = batch['label'].to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.scaler is not None:
                with autocast():
                    outputs = self.model(input_ids, attention_mask, numeric_features)
                    if classifier_config.TASK_TYPE == "regression":
                        outputs = outputs.squeeze(-1)
                    loss = self.criterion(outputs, labels)

                # Backward pass with scaled gradients
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    classifier_config.MAX_GRAD_NORM
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Regular forward/backward
                outputs = self.model(input_ids, attention_mask, numeric_features)
                if classifier_config.TASK_TYPE == "regression":
                    outputs = outputs.squeeze(-1)
                loss = self.criterion(outputs, labels)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    classifier_config.MAX_GRAD_NORM
                )
                self.optimizer.step()

            # Update scheduler
            self.scheduler.step()

            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': loss.item()})

        avg_loss = total_loss / num_batches
        return avg_loss

    def validate(self) -> Tuple[float, Dict]:
        """
        Validate model

        Returns:
            Tuple of (avg_loss, metrics_dict)
        """
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                numeric_features = batch['numeric_features'].to(self.device)
                labels = batch['label'].to(self.device)

                # Forward pass
                outputs = self.model(input_ids, attention_mask, numeric_features)

                if classifier_config.TASK_TYPE == "regression":
                    outputs = outputs.squeeze(-1)
                    loss = self.criterion(outputs, labels)
                    preds = outputs.cpu().numpy()
                    probs = None
                else:  # classification
                    loss = self.criterion(outputs, labels)
                    probs = torch.softmax(outputs, dim=1)
                    preds = torch.argmax(probs, dim=1).cpu().numpy()
                    probs = probs.cpu().numpy()

                total_loss += loss.item()
                all_preds.append(preds)
                all_labels.append(labels.cpu().numpy())
                if probs is not None:
                    all_probs.append(probs)

        # Compute metrics
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        if all_probs:
            all_probs = np.concatenate(all_probs)
        else:
            all_probs = None

        metrics = compute_metrics(all_labels, all_preds, all_probs)
        avg_loss = total_loss / len(self.val_loader)

        return avg_loss, metrics

    def train(self):
        """
        Main training loop

        Trains model from scratch for NUM_EPOCHS epochs with early stopping.
        """
        logger.info("=" * 80)
        logger.info("STARTING TRAINING FROM SCRATCH")
        logger.info("=" * 80)

        # Print model info
        param_counts = count_parameters(self.model)
        logger.info(f"Model parameters: {param_counts['trainable']:,} trainable")

        start_time = time.time()

        for epoch in range(classifier_config.NUM_EPOCHS):
            self.current_epoch = epoch

            logger.info(f"\nEpoch {epoch + 1}/{classifier_config.NUM_EPOCHS}")

            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            logger.info(f"Train Loss: {train_loss:.4f}")

            # Validate
            val_loss, val_metrics = self.validate()
            self.val_losses.append(val_loss)
            self.val_metrics.append(val_metrics)

            logger.info(f"Val Loss: {val_loss:.4f}")
            for metric_name, metric_value in val_metrics.items():
                logger.info(f"  {metric_name}: {metric_value:.4f}")

            # Log to TensorBoard
            if self.writer is not None:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('LR', self.optimizer.param_groups[0]['lr'], epoch)
                for metric_name, metric_value in val_metrics.items():
                    self.writer.add_scalar(f'Metrics/{metric_name}', metric_value, epoch)

            # Check for improvement
            current_metric = val_metrics.get(
                classifier_config.METRIC_FOR_BEST_MODEL.replace('val_', ''),
                val_metrics.get('f1', 0.0)
            )

            if current_metric > self.best_val_metric + classifier_config.EARLY_STOPPING_DELTA:
                self.best_val_metric = current_metric
                self.best_epoch = epoch
                self.epochs_without_improvement = 0

                # Save best model
                self.save_checkpoint(best=True)
                logger.info(f"✓ New best model! Metric: {current_metric:.4f}")

            else:
                self.epochs_without_improvement += 1
                logger.info(f"No improvement for {self.epochs_without_improvement} epochs")

            # Save regular checkpoint
            if (epoch + 1) % classifier_config.SAVE_EVERY_N_EPOCHS == 0:
                self.save_checkpoint(epoch=epoch)

            # Early stopping
            if self.epochs_without_improvement >= classifier_config.EARLY_STOPPING_PATIENCE:
                logger.info(f"\nEarly stopping after {epoch + 1} epochs")
                break

        # Training complete
        total_time = time.time() - start_time
        logger.info("=" * 80)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Total time: {total_time / 60:.2f} minutes")
        logger.info(f"Best epoch: {self.best_epoch + 1}")
        logger.info(f"Best metric: {self.best_val_metric:.4f}")

        # Save training history
        self.save_training_history()

        # Test on best model if test set available
        if self.test_loader is not None:
            logger.info("\nEvaluating on test set...")
            self.load_checkpoint(best=True)
            test_results = evaluate_model(
                self.model,
                self.test_loader,
                self.device,
                save_dir=classifier_config.RESULTS_DIR / self.experiment_name
            )
            logger.info("Test results:")
            for metric, value in test_results['metrics'].items():
                logger.info(f"  {metric}: {value:.4f}")

    def save_checkpoint(self, epoch: int = None, best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_metric': self.best_val_metric,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics,
        }

        save_path = classifier_config.get_model_path(epoch=epoch, best=best)
        torch.save(checkpoint, save_path)
        logger.info(f"Saved checkpoint to {save_path}")

    def load_checkpoint(self, epoch: int = None, best: bool = False):
        """Load model checkpoint"""
        load_path = classifier_config.get_model_path(epoch=epoch, best=best)
        checkpoint = torch.load(load_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_metric = checkpoint['best_val_metric']

        logger.info(f"Loaded checkpoint from {load_path}")

    def save_training_history(self):
        """Save training history to JSON"""
        history = {
            'experiment_name': self.experiment_name,
            'num_epochs': self.current_epoch + 1,
            'best_epoch': self.best_epoch,
            'best_val_metric': self.best_val_metric,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': [
                {k: float(v) for k, v in m.items()} for m in self.val_metrics
            ],
            'config': {
                'model_name': classifier_config.MODEL_NAME,
                'batch_size': classifier_config.BATCH_SIZE,
                'learning_rate': classifier_config.LEARNING_RATE,
                'num_epochs': classifier_config.NUM_EPOCHS,
            }
        }

        save_path = classifier_config.RESULTS_DIR / f"{self.experiment_name}_history.json"
        with open(save_path, 'w') as f:
            json.dump(history, f, indent=2)

        logger.info(f"Saved training history to {save_path}")


def main():
    """Main training function"""
    logger.info("Character Importance Classifier - Training from Scratch")
    classifier_config.print_config()

    # Set seed
    set_seed(classifier_config.RANDOM_SEED)

    # Check for data
    data_path = classifier_config.LABELED_DATA_DIR / "character_dataset.csv"
    if not data_path.exists():
        logger.error(f"No dataset found at {data_path}")
        logger.error("Please run data_collector.py first to collect training data")
        return

    # Split data
    logger.info("Splitting data...")
    train_df, val_df, test_df = load_and_split_data(data_path)

    # Create dataloaders
    logger.info("Creating dataloaders...")
    train_path = classifier_config.PROCESSED_DATA_DIR / "train.csv"
    val_path = classifier_config.PROCESSED_DATA_DIR / "val.csv"
    test_path = classifier_config.PROCESSED_DATA_DIR / "test.csv"

    train_loader, val_loader, test_loader, scaler = create_dataloaders(
        train_path, val_path, test_path
    )

    # Create model
    logger.info("Creating model...")
    model = create_model(model_type="multimodal")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader
    )

    # Train
    trainer.train()

    logger.info("\n✓ Training complete! Model saved to:")
    logger.info(f"  {classifier_config.get_model_path(best=True)}")


if __name__ == "__main__":
    main()
