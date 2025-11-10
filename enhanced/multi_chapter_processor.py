"""
Multi-Chapter Processor for VoiceScore
Process multiple chapters while maintaining voice consistency across the series
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from enhanced.enhanced_voicescore_pipeline import EnhancedVoiceScorePipeline
from enhanced.voice_profile_manager import NovelVoiceProfileManager, NovelSeriesDatabase
from voicescore_config import OUTPUT_BASE_DIR


class MultiChapterProcessor:
    """
    Process multiple chapters of a novel series while maintaining character voice consistency
    """

    def __init__(self, novel_title: str,
                 novel_id: str = None,
                 device: str = "auto",
                 use_neural_coref: bool = True):
        """
        Initialize multi-chapter processor

        Args:
            novel_title: Title of the novel series
            novel_id: Unique identifier (auto-generated if None)
            device: Computing device ('auto', 'cuda', 'cpu')
            use_neural_coref: Whether to use neural coreference resolution
        """
        self.novel_title = novel_title
        self.device = device
        self.use_neural_coref = use_neural_coref

        # Initialize voice profile manager
        self.profile_manager = NovelVoiceProfileManager(
            novel_id=novel_id,
            novel_title=novel_title
        )

        # Register in database
        self.db = NovelSeriesDatabase()
        self.db.register_novel(
            novel_id=self.profile_manager.novel_id,
            novel_title=novel_title
        )

        # Initialize pipeline (will be recreated per chapter with loaded profiles)
        self.pipeline = None

        logging.info("="*80)
        logging.info(f"Multi-Chapter Processor initialized")
        logging.info(f"  Novel: {novel_title}")
        logging.info(f"  Novel ID: {self.profile_manager.novel_id}")
        logging.info(f"  Existing characters: {len(self.profile_manager.voice_profiles)}")
        logging.info("="*80)

    def process_chapter(self, chapter_url: str,
                       chapter_number: int = None,
                       custom_voice_descriptions: Optional[Dict[str, str]] = None,
                       voice_samples: Optional[Dict[str, str]] = None) -> Dict:
        """
        Process a single chapter, reusing existing voice profiles

        Args:
            chapter_url: URL of the chapter to process
            chapter_number: Chapter number (for organization)
            custom_voice_descriptions: Optional custom descriptions for new characters
            voice_samples: Optional audio samples for new characters

        Returns:
            Processing results dictionary
        """
        logging.info("\n" + "="*80)
        logging.info(f"Processing Chapter {chapter_number or 'Unknown'}")
        logging.info(f"URL: {chapter_url}")
        logging.info("="*80)

        # Create output directory for this chapter
        chapter_dir_name = f"chapter_{chapter_number:04d}" if chapter_number else "chapter_unknown"
        output_dir = OUTPUT_BASE_DIR / self.profile_manager.novel_id / chapter_dir_name

        # Initialize pipeline
        self.pipeline = EnhancedVoiceScorePipeline(
            output_dir=str(output_dir),
            device=self.device,
            use_neural_coref=self.use_neural_coref
        )

        # Load existing voice profiles into TTS engine
        existing_profiles = self.profile_manager.load_profiles()
        if existing_profiles:
            logging.info(f"Loading {len(existing_profiles)} existing voice profiles...")

            # Inject existing profiles into the TTS engine
            for char_name, profile in existing_profiles.items():
                self.pipeline.tts_engine.voice_manager.voice_profiles[char_name] = profile
                logging.info(f"  ✓ Loaded profile for: {char_name}")

        # Process the chapter
        try:
            results = self.pipeline.process_web_novel_enhanced(
                url=chapter_url,
                custom_voice_descriptions=custom_voice_descriptions,
                voice_samples=voice_samples
            )

            # Extract voice profiles from this chapter
            chapter_profiles = self.pipeline.tts_engine.voice_manager.voice_profiles

            # Identify new characters
            new_characters = [
                char for char in chapter_profiles.keys()
                if not char.startswith("TTS_Speaker_") and char != "Narrator"
                   and not self.profile_manager.has_character(char)
            ]

            # Save updated profiles
            chapter_info = {
                'chapter_number': chapter_number,
                'url': chapter_url,
                'new_characters': new_characters
            }

            self.profile_manager.save_profiles(chapter_profiles, chapter_info)

            # Add summary to results
            results['novel_info'] = {
                'novel_title': self.novel_title,
                'novel_id': self.profile_manager.novel_id,
                'chapter_number': chapter_number,
                'new_characters': new_characters,
                'total_characters': len(self.profile_manager.voice_profiles),
                'chapters_processed': len(self.profile_manager.metadata['chapters_processed'])
            }

            logging.info("\n" + "="*80)
            logging.info("Chapter Processing Complete")
            logging.info(f"  New characters: {len(new_characters)}")
            if new_characters:
                logging.info(f"    {', '.join(new_characters)}")
            logging.info(f"  Total series characters: {results['novel_info']['total_characters']}")
            logging.info("="*80 + "\n")

            return results

        except Exception as e:
            logging.error(f"Failed to process chapter {chapter_number}: {e}")
            raise

    def process_multiple_chapters(self, chapter_urls: List[str],
                                  start_chapter: int = 1,
                                  custom_voice_descriptions: Optional[Dict[str, str]] = None,
                                  voice_samples: Optional[Dict[str, str]] = None) -> List[Dict]:
        """
        Process multiple chapters sequentially

        Args:
            chapter_urls: List of chapter URLs
            start_chapter: Starting chapter number
            custom_voice_descriptions: Voice descriptions for characters
            voice_samples: Audio samples for characters

        Returns:
            List of results for each chapter
        """
        all_results = []

        logging.info("="*80)
        logging.info(f"Multi-Chapter Processing: {self.novel_title}")
        logging.info(f"  Total chapters: {len(chapter_urls)}")
        logging.info(f"  Starting from: Chapter {start_chapter}")
        logging.info("="*80 + "\n")

        for i, url in enumerate(chapter_urls):
            chapter_num = start_chapter + i

            try:
                results = self.process_chapter(
                    chapter_url=url,
                    chapter_number=chapter_num,
                    custom_voice_descriptions=custom_voice_descriptions,
                    voice_samples=voice_samples
                )

                all_results.append(results)

                # Progress summary
                logging.info(f"Progress: {i+1}/{len(chapter_urls)} chapters complete")

            except Exception as e:
                logging.error(f"Failed on chapter {chapter_num}: {e}")
                logging.info("Continuing with next chapter...")

        # Final summary
        logging.info("\n" + "="*80)
        logging.info("Multi-Chapter Processing Complete")
        logging.info(f"  Chapters processed: {len(all_results)}/{len(chapter_urls)}")
        logging.info(f"  Total characters: {len(self.profile_manager.voice_profiles)}")
        logging.info("="*80)

        return all_results

    def get_novel_stats(self) -> Dict:
        """Get statistics about the novel series"""
        return self.profile_manager.get_stats()

    def list_characters(self):
        """Print list of all characters with voice info"""
        print("\n" + "="*80)
        print(f"Characters in {self.novel_title}")
        print("="*80)

        for char_name in self.profile_manager.get_all_characters():
            profile = self.profile_manager.get_profile(char_name)
            print(f"\n{char_name}:")
            print(f"  Voice ID: {profile.voice_id}")
            print(f"  Description: {profile.voice_description}")
            print(f"  Gender: {profile.gender}")
            print(f"  TTS Speaker: {profile.tts_speaker_id}")

        print("="*80)


def process_novel_from_config(config_file: str):
    """
    Process novel from a configuration file

    Config format (JSON):
    {
        "novel_title": "Absolute Resonance",
        "chapters": [
            {"number": 1481, "url": "https://..."},
            {"number": 1482, "url": "https://..."}
        ],
        "voice_descriptions": {
            "Li Luo": "confident young male voice",
            ...
        }
    }
    """
    with open(config_file, 'r') as f:
        config = json.load(f)

    processor = MultiChapterProcessor(
        novel_title=config['novel_title'],
        device=config.get('device', 'auto')
    )

    chapter_urls = [ch['url'] for ch in config['chapters']]
    start_chapter = config['chapters'][0]['number'] if config['chapters'] else 1

    results = processor.process_multiple_chapters(
        chapter_urls=chapter_urls,
        start_chapter=start_chapter,
        custom_voice_descriptions=config.get('voice_descriptions')
    )

    return results


def main():
    """Example usage of multi-chapter processor"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    # Example: Process multiple chapters of Absolute Resonance
    processor = MultiChapterProcessor(
        novel_title="Absolute Resonance",
        device="auto"
    )

    # Custom voice descriptions (will be applied to ALL chapters)
    custom_voices = {
        "Li Luo": "confident, determined young male voice with heroic resonance",
        "Jiang Qing'e": "elegant, strong female voice with authoritative presence",
        "Li Lingjing": "wise, mature female voice with caring undertones",
        "Yu Lang": "deep, powerful male voice with commanding authority",
    }

    # Chapter URLs
    chapters = [
        "https://readnovelfull.com/absolute-resonance/chapter-1481-four-sword-realm-goddess-divineflame-mirror.html",
        # Add more chapters here
    ]

    # Process all chapters
    results = processor.process_multiple_chapters(
        chapter_urls=chapters,
        start_chapter=1481,
        custom_voice_descriptions=custom_voices
    )

    # Show statistics
    stats = processor.get_novel_stats()
    print("\n" + "="*80)
    print("Novel Processing Statistics")
    print("="*80)
    print(f"Novel: {stats['novel_title']}")
    print(f"Total Characters: {stats['total_characters']}")
    print(f"Chapters Processed: {stats['chapters_processed']}")
    print(f"Characters: {', '.join(stats['character_names'])}")
    print("="*80)


if __name__ == "__main__":
    main()
