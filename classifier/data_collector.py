"""
Data Collection and Labeling System for Character Importance Classifier

This script collects character data from the VoiceScore pipeline and creates
labeled training data for the character importance classifier.
"""

import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from tqdm import tqdm
import logging

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from enhanced.enhanced_voicescore_pipeline import EnhancedVoiceScorePipeline
import config as classifier_config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CharacterDataCollector:
    """
    Collects character data from web novels and creates labeled dataset
    for training the character importance classifier.
    """

    def __init__(self, output_dir: Path = None):
        """
        Initialize data collector

        Args:
            output_dir: Directory to save collected data
        """
        self.output_dir = output_dir or classifier_config.LABELED_DATA_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize VoiceScore pipeline
        logger.info("Initializing VoiceScore pipeline...")
        self.pipeline = EnhancedVoiceScorePipeline()

        self.collected_data = []

    def collect_from_url(self, url: str, novel_id: str = None) -> List[Dict]:
        """
        Process a single novel chapter and extract character features

        Args:
            url: URL of the novel chapter
            novel_id: Unique identifier for the novel

        Returns:
            List of character feature dictionaries
        """
        logger.info(f"Processing URL: {url}")

        try:
            # Run VoiceScore pipeline
            results = self.pipeline.process_web_novel_enhanced(url=url)

            # Extract character data
            character_data = self._extract_character_features(
                results,
                url=url,
                novel_id=novel_id
            )

            logger.info(f"Extracted {len(character_data)} characters")
            return character_data

        except Exception as e:
            logger.error(f"Error processing {url}: {e}")
            return []

    def _extract_character_features(
        self,
        results: Dict,
        url: str = None,
        novel_id: str = None
    ) -> List[Dict]:
        """
        Extract features from VoiceScore results

        Args:
            results: VoiceScore pipeline results
            url: Source URL
            novel_id: Novel identifier

        Returns:
            List of character feature dictionaries with labels
        """
        character_data = []

        # Get character analysis from results
        if 'character_memory' not in results:
            logger.warning("No character memory in results")
            return []

        character_memory = results['character_memory']
        total_sentences = results.get('sentences_processed', 0)

        for char_name, char_info in character_memory.items():
            # Apply minimum mention filter
            mention_count = char_info.get('mention_count', 0)
            if mention_count < classifier_config.MIN_MENTIONS_FOR_LABELING:
                continue

            # Extract features
            features = self._compute_features(
                char_name,
                char_info,
                total_sentences
            )

            # Compute importance score (ground truth)
            importance_score = self._compute_importance_score(char_info)

            # Convert to class label
            importance_label = self._score_to_label(importance_score)

            # Create data point
            data_point = {
                # Metadata
                'character_name': char_name,
                'novel_id': novel_id or 'unknown',
                'source_url': url or 'unknown',

                # Features (numeric)
                **features,

                # Text features
                'context_text': self._get_character_context(char_info),

                # Labels
                'importance_score': importance_score,  # Regression target
                'importance_label': importance_label,  # Classification target
                'importance_class': self._label_to_class_idx(importance_label),

                # Raw data (for analysis)
                'raw_char_info': json.dumps(char_info, default=str)
            }

            character_data.append(data_point)

        return character_data

    def _compute_features(
        self,
        char_name: str,
        char_info: Dict,
        total_sentences: int
    ) -> Dict:
        """
        Compute numeric features for a character

        Args:
            char_name: Character name
            char_info: Character information from VoiceScore
            total_sentences: Total sentences in chapter

        Returns:
            Dictionary of features
        """
        # Basic counts
        mention_count = char_info.get('mention_count', 0)
        dialogue_count = len(char_info.get('dialogue_lines', []))

        # Relationships
        relationships = char_info.get('relationships', {})
        num_relationships = len(relationships)

        # Recency (normalized)
        last_mentioned = char_info.get('last_mentioned', 0)
        recency = last_mentioned / max(total_sentences, 1)

        # Context
        context_sentences = char_info.get('context', [])
        context_length = sum(len(s) for s in context_sentences)
        avg_context_length = context_length / max(len(context_sentences), 1)

        # Position in story
        first_mention = char_info.get('first_mention', 0)
        sentence_position = first_mention / max(total_sentences, 1)

        # Gender confidence
        gender = char_info.get('gender', 'unknown')
        gender_confidence = 1.0 if gender in ['male', 'female'] else 0.5

        # Has description
        has_description = bool(char_info.get('description'))

        # Computed features
        mention_frequency = mention_count / max(total_sentences, 1)
        dialogue_ratio = dialogue_count / max(mention_count, 1)

        return {
            'mention_count': mention_count,
            'dialogue_count': dialogue_count,
            'num_relationships': num_relationships,
            'recency': recency,
            'context_length': context_length,
            'avg_context_length': avg_context_length,
            'sentence_position': sentence_position,
            'gender_confidence': gender_confidence,
            'has_description': int(has_description),
            'mention_frequency': mention_frequency,
            'dialogue_ratio': dialogue_ratio,
            'total_sentences': total_sentences,
        }

    def _compute_importance_score(self, char_info: Dict) -> float:
        """
        Compute importance score (same formula as VoiceScore)

        This is the ground truth label for training.

        Args:
            char_info: Character information

        Returns:
            Importance score between 0 and 1
        """
        mention_count = char_info.get('mention_count', 0)
        last_mentioned = char_info.get('last_mentioned', 0)
        relationships = char_info.get('relationships', {})
        context_window_size = 15  # Default from VoiceScore

        # Mention score (40%)
        mention_score = min(mention_count / 10.0, 1.0)

        # Recency score (30%)
        recency_score = 1.0 - (context_window_size - last_mentioned) / context_window_size
        recency_score = max(0.0, min(1.0, recency_score))

        # Relationship score (30%)
        num_characters = len(char_info.get('all_characters', {}))
        relationship_score = len(relationships) / max(num_characters - 1, 1)
        relationship_score = min(relationship_score, 1.0)

        # Weighted combination
        importance = (
            mention_score * 0.4 +
            recency_score * 0.3 +
            relationship_score * 0.3
        )

        return float(importance)

    def _score_to_label(self, score: float) -> str:
        """Convert importance score to class label"""
        thresholds = classifier_config.IMPORTANCE_THRESHOLDS

        if score < thresholds['medium']:
            return 'low'
        elif score < thresholds['high']:
            return 'medium'
        else:
            return 'high'

    def _label_to_class_idx(self, label: str) -> int:
        """Convert string label to class index"""
        label_map = {'low': 0, 'medium': 1, 'high': 2}
        return label_map.get(label, 0)

    def _get_character_context(self, char_info: Dict) -> str:
        """
        Get text context for character (for BERT input)

        Args:
            char_info: Character information

        Returns:
            Concatenated context text
        """
        context_sentences = char_info.get('context', [])
        dialogue_lines = char_info.get('dialogue_lines', [])

        # Combine context and dialogue
        all_text = context_sentences + dialogue_lines

        # Take last N sentences
        max_sentences = classifier_config.CONTEXT_WINDOW
        recent_text = all_text[-max_sentences:]

        # Join with spaces
        context = ' '.join(recent_text)

        # Truncate to reasonable length
        max_chars = 2000
        if len(context) > max_chars:
            context = context[:max_chars]

        return context

    def collect_from_urls(self, urls: List[str], novel_id: str = None) -> None:
        """
        Collect data from multiple URLs

        Args:
            urls: List of URLs to process
            novel_id: Novel identifier
        """
        for url in tqdm(urls, desc="Collecting data"):
            data = self.collect_from_url(url, novel_id=novel_id)
            self.collected_data.extend(data)

    def save_dataset(self, filename: str = "character_dataset.csv") -> Path:
        """
        Save collected data to CSV

        Args:
            filename: Output filename

        Returns:
            Path to saved file
        """
        if not self.collected_data:
            logger.warning("No data to save!")
            return None

        df = pd.DataFrame(self.collected_data)
        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False)

        logger.info(f"Saved {len(df)} samples to {output_path}")
        logger.info(f"Class distribution:\n{df['importance_label'].value_counts()}")

        return output_path

    def generate_statistics(self) -> Dict:
        """Generate statistics about collected data"""
        if not self.collected_data:
            return {}

        df = pd.DataFrame(self.collected_data)

        stats = {
            'total_samples': len(df),
            'class_distribution': df['importance_label'].value_counts().to_dict(),
            'feature_statistics': df[classifier_config.FEATURES].describe().to_dict(),
            'novels_processed': df['novel_id'].nunique(),
        }

        return stats


def collect_sample_data():
    """
    Collect sample data for demonstration

    This uses the default ReadNovelFull URL from the VoiceScore pipeline
    """
    logger.info("Starting sample data collection...")

    collector = CharacterDataCollector()

    # Sample URLs (replace with real novel URLs)
    sample_urls = [
        # Add your novel chapter URLs here
        # Example: "https://readnovelfull.com/lord-of-the-mysteries/chapter-1.html"
    ]

    if not sample_urls:
        logger.warning("No URLs provided. Using default VoiceScore URL...")
        # Let pipeline use its default URL
        data = collector.collect_from_url(url=None, novel_id="sample")
        collector.collected_data.extend(data)
    else:
        collector.collect_from_urls(sample_urls, novel_id="sample_novel")

    # Save dataset
    output_path = collector.save_dataset()

    # Print statistics
    stats = collector.generate_statistics()
    logger.info(f"\nDataset Statistics:")
    logger.info(json.dumps(stats, indent=2))

    return output_path


if __name__ == "__main__":
    # Collect sample data
    output_path = collect_sample_data()
    print(f"\n✓ Dataset saved to: {output_path}")
    print("\nNext steps:")
    print("1. Add more novel URLs to sample_urls list")
    print("2. Run this script again to collect more data")
    print("3. Once you have enough data (~100+ samples), run train.py")
