"""
Inference Script for Character Importance Classifier

Use trained model to predict character importance on new data.
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Union
import json
import logging

import config as classifier_config
from model import create_model, CharacterImportanceClassifier
from dataset import CharacterImportanceDataset
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CharacterImportancePredictor:
    """
    Predictor class for character importance

    Loads trained model and makes predictions on new character data.
    """

    def __init__(
        self,
        model_path: Path = None,
        device: str = None
    ):
        """
        Initialize predictor

        Args:
            model_path: Path to trained model checkpoint
            device: Device to use (cuda/cpu)
        """
        self.device = device or classifier_config.DEVICE
        self.model_path = model_path or classifier_config.get_model_path(best=True)

        # Load tokenizer
        logger.info("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(classifier_config.MODEL_NAME)

        # Load model
        logger.info(f"Loading model from {self.model_path}")
        self.model = self._load_model()
        self.model.eval()
        self.model.to(self.device)

        logger.info("Predictor ready!")

    def _load_model(self) -> torch.nn.Module:
        """Load trained model from checkpoint"""
        # Create model
        model = create_model(model_type="multimodal")

        # Load weights
        checkpoint = torch.load(self.model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])

        return model

    def predict_single(
        self,
        context_text: str,
        numeric_features: Dict[str, float]
    ) -> Dict:
        """
        Predict importance for a single character

        Args:
            context_text: Text context for character
            numeric_features: Dictionary of numeric features

        Returns:
            Dictionary with prediction results
        """
        # Tokenize text
        encoded = self.tokenizer(
            context_text,
            max_length=classifier_config.MAX_LENGTH,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)

        # Prepare numeric features
        feature_values = []
        for feature_name in classifier_config.FEATURES:
            feature_values.append(numeric_features.get(feature_name, 0.0))

        numeric_tensor = torch.FloatTensor([feature_values]).to(self.device)

        # Predict
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask, numeric_tensor)

            if classifier_config.TASK_TYPE == "classification":
                probs = torch.softmax(outputs, dim=1)
                pred_class = torch.argmax(probs, dim=1).item()
                pred_label = classifier_config.CLASS_NAMES[pred_class]
                confidence = probs[0, pred_class].item()

                result = {
                    'predicted_class': pred_class,
                    'predicted_label': pred_label,
                    'confidence': confidence,
                    'probabilities': {
                        classifier_config.CLASS_NAMES[i]: probs[0, i].item()
                        for i in range(len(classifier_config.CLASS_NAMES))
                    }
                }
            else:  # regression
                score = outputs.squeeze(-1).item()
                result = {
                    'predicted_score': score
                }

        return result

    def predict_batch(
        self,
        data: List[Dict]
    ) -> List[Dict]:
        """
        Predict importance for multiple characters

        Args:
            data: List of dictionaries with 'context_text' and numeric features

        Returns:
            List of prediction dictionaries
        """
        results = []

        for item in data:
            context_text = item.get('context_text', '')
            numeric_features = {
                k: v for k, v in item.items()
                if k in classifier_config.FEATURES
            }

            result = self.predict_single(context_text, numeric_features)
            result['character_name'] = item.get('character_name', 'Unknown')
            results.append(result)

        return results

    def predict_from_csv(
        self,
        csv_path: Path,
        output_path: Path = None
    ) -> pd.DataFrame:
        """
        Predict from CSV file

        Args:
            csv_path: Path to CSV with character data
            output_path: Path to save predictions (optional)

        Returns:
            DataFrame with predictions
        """
        logger.info(f"Loading data from {csv_path}")
        df = pd.read_csv(csv_path)

        # Predict for each row
        predictions = []
        for _, row in df.iterrows():
            context_text = str(row.get('context_text', ''))
            numeric_features = {
                feature: row.get(feature, 0.0)
                for feature in classifier_config.FEATURES
            }

            pred = self.predict_single(context_text, numeric_features)
            pred['character_name'] = row.get('character_name', 'Unknown')
            predictions.append(pred)

        # Create results DataFrame
        pred_df = pd.DataFrame(predictions)

        # Add original columns
        for col in df.columns:
            if col not in pred_df.columns:
                pred_df[col] = df[col]

        # Save if output path provided
        if output_path is not None:
            pred_df.to_csv(output_path, index=False)
            logger.info(f"Saved predictions to {output_path}")

        return pred_df


def predict_from_voicescore_results(
    voicescore_results: Dict,
    model_path: Path = None
) -> Dict:
    """
    Predict character importance from VoiceScore pipeline results

    This allows you to use the trained classifier to improve
    character importance scoring in the VoiceScore pipeline.

    Args:
        voicescore_results: Results dictionary from VoiceScore pipeline
        model_path: Path to trained model

    Returns:
        Updated character memory with predicted importance scores
    """
    predictor = CharacterImportancePredictor(model_path=model_path)

    character_memory = voicescore_results.get('character_memory', {})
    total_sentences = voicescore_results.get('sentences_processed', 0)

    updated_memory = {}

    for char_name, char_info in character_memory.items():
        # Extract features (same as data_collector.py)
        mention_count = char_info.get('mention_count', 0)
        dialogue_count = len(char_info.get('dialogue_lines', []))
        num_relationships = len(char_info.get('relationships', {}))
        last_mentioned = char_info.get('last_mentioned', 0)

        context_sentences = char_info.get('context', [])
        context_text = ' '.join(context_sentences[-5:])  # Last 5 sentences

        numeric_features = {
            'mention_count': mention_count,
            'dialogue_count': dialogue_count,
            'num_relationships': num_relationships,
            'recency': last_mentioned / max(total_sentences, 1),
            'context_length': sum(len(s) for s in context_sentences),
            'avg_context_length': sum(len(s) for s in context_sentences) / max(len(context_sentences), 1),
            'sentence_position': char_info.get('first_mention', 0) / max(total_sentences, 1),
            'gender_confidence': 1.0 if char_info.get('gender') in ['male', 'female'] else 0.5,
            'has_description': int(bool(char_info.get('description'))),
            'mention_frequency': mention_count / max(total_sentences, 1),
            'dialogue_ratio': dialogue_count / max(mention_count, 1),
            'total_sentences': total_sentences,
        }

        # Predict
        prediction = predictor.predict_single(context_text, numeric_features)

        # Update character info
        char_info['ml_predicted_importance'] = prediction
        updated_memory[char_name] = char_info

    logger.info(f"Predicted importance for {len(updated_memory)} characters")
    return updated_memory


def main():
    """Example usage"""
    # Example: Predict on test set
    test_path = classifier_config.PROCESSED_DATA_DIR / "test.csv"

    if not test_path.exists():
        logger.error(f"No test data found at {test_path}")
        logger.info("Please run data_collector.py and train.py first")
        return

    # Create predictor
    predictor = CharacterImportancePredictor()

    # Predict from CSV
    output_path = classifier_config.RESULTS_DIR / "test_predictions.csv"
    predictions = predictor.predict_from_csv(test_path, output_path)

    # Print summary
    logger.info("\nPrediction Summary:")
    if 'predicted_label' in predictions.columns:
        logger.info(predictions['predicted_label'].value_counts())

    logger.info(f"\nSaved predictions to {output_path}")


if __name__ == "__main__":
    main()
