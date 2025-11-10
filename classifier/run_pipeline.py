"""
Complete Pipeline Runner

Runs the entire pipeline from data collection to evaluation.
Perfect for demonstrations and quick experiments.
"""

import logging
from pathlib import Path
import sys

import config as classifier_config
from data_collector import CharacterDataCollector
from dataset import load_and_split_data, create_dataloaders
from model import create_model
from train import Trainer, set_seed
from evaluate import evaluate_model

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_full_pipeline(
    novel_urls: list = None,
    skip_data_collection: bool = False,
    experiment_name: str = None
):
    """
    Run complete pipeline from start to finish

    Args:
        novel_urls: List of novel URLs to collect data from
        skip_data_collection: If True, use existing dataset
        experiment_name: Name for this experiment run
    """
    logger.info("=" * 80)
    logger.info("CHARACTER IMPORTANCE CLASSIFIER - FULL PIPELINE")
    logger.info("=" * 80)

    # Set seed for reproducibility
    set_seed(classifier_config.RANDOM_SEED)

    # Step 1: Data Collection
    dataset_path = classifier_config.LABELED_DATA_DIR / "character_dataset.csv"

    if not skip_data_collection or not dataset_path.exists():
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: DATA COLLECTION")
        logger.info("=" * 80)

        collector = CharacterDataCollector()

        if novel_urls and len(novel_urls) > 0:
            logger.info(f"Collecting data from {len(novel_urls)} URLs...")
            collector.collect_from_urls(novel_urls, novel_id="custom_novel")
        else:
            logger.info("Using default VoiceScore URL for demo...")
            data = collector.collect_from_url(url=None, novel_id="demo")
            collector.collected_data.extend(data)

        dataset_path = collector.save_dataset()
        stats = collector.generate_statistics()
        logger.info(f"Collected {stats['total_samples']} samples")
        logger.info(f"Class distribution: {stats['class_distribution']}")
    else:
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: USING EXISTING DATASET")
        logger.info("=" * 80)
        logger.info(f"Dataset found at {dataset_path}")

    # Step 2: Data Splitting
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: DATA SPLITTING")
    logger.info("=" * 80)

    train_df, val_df, test_df = load_and_split_data(dataset_path)

    # Step 3: Create DataLoaders
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: CREATING DATALOADERS")
    logger.info("=" * 80)

    train_path = classifier_config.PROCESSED_DATA_DIR / "train.csv"
    val_path = classifier_config.PROCESSED_DATA_DIR / "val.csv"
    test_path = classifier_config.PROCESSED_DATA_DIR / "test.csv"

    train_loader, val_loader, test_loader, scaler = create_dataloaders(
        train_path, val_path, test_path
    )

    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    logger.info(f"Test batches: {len(test_loader)}")

    # Step 4: Model Creation
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: MODEL CREATION")
    logger.info("=" * 80)

    model = create_model(model_type="multimodal")
    logger.info(f"Created model: {model.__class__.__name__}")

    # Step 5: Training
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: TRAINING")
    logger.info("=" * 80)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        experiment_name=experiment_name
    )

    trainer.train()

    # Step 6: Final Evaluation
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: FINAL EVALUATION")
    logger.info("=" * 80)

    # Load best model
    trainer.load_checkpoint(best=True)

    # Evaluate on test set
    test_results = evaluate_model(
        model=trainer.model,
        dataloader=test_loader,
        device=trainer.device,
        save_dir=classifier_config.RESULTS_DIR / (experiment_name or "final")
    )

    logger.info("\n" + "=" * 80)
    logger.info("FINAL TEST RESULTS")
    logger.info("=" * 80)
    for metric, value in test_results['metrics'].items():
        logger.info(f"{metric}: {value:.4f}")

    # Step 7: Summary
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE COMPLETE!")
    logger.info("=" * 80)
    logger.info(f"\nBest model saved to:")
    logger.info(f"  {classifier_config.get_model_path(best=True)}")
    logger.info(f"\nResults saved to:")
    logger.info(f"  {classifier_config.RESULTS_DIR}")
    logger.info(f"\nTensorBoard logs:")
    logger.info(f"  {classifier_config.LOGS_DIR}")
    logger.info("\nTo view training logs:")
    logger.info(f"  tensorboard --logdir={classifier_config.LOGS_DIR}")

    return test_results


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Character Importance Classifier - Full Pipeline"
    )
    parser.add_argument(
        '--urls',
        nargs='+',
        help='Novel chapter URLs to collect data from'
    )
    parser.add_argument(
        '--skip-collection',
        action='store_true',
        help='Skip data collection and use existing dataset'
    )
    parser.add_argument(
        '--name',
        type=str,
        default=None,
        help='Experiment name'
    )

    args = parser.parse_args()

    # Run pipeline
    results = run_full_pipeline(
        novel_urls=args.urls,
        skip_data_collection=args.skip_collection,
        experiment_name=args.name
    )

    logger.info("\n✓ All done! Check outputs/ directory for results.")


if __name__ == "__main__":
    main()
