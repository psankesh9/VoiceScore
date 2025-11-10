"""
Persistent Voice Profile Manager for Multi-Chapter Processing
Handles saving/loading of character voice profiles across chapters and novels
"""

import json
import logging
import pickle
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from voicescore_config import VOICE_PROFILES_DIR, NOVEL_DATABASE_DIR
from enhanced.enhanced_voice_embeddings import EnhancedVoiceProfile

class NovelVoiceProfileManager:
    """Manages voice profiles across multiple chapters of a novel series"""

    def __init__(self, novel_id: str = None, novel_title: str = None):
        """
        Initialize manager for a specific novel

        Args:
            novel_id: Unique identifier for the novel (auto-generated from title if None)
            novel_title: Human-readable title of the novel
        """
        self.novel_title = novel_title or "unknown_novel"
        self.novel_id = novel_id or self._generate_novel_id(self.novel_title)

        # Paths
        self.novel_dir = VOICE_PROFILES_DIR / self.novel_id
        self.novel_dir.mkdir(parents=True, exist_ok=True)

        self.profile_file = self.novel_dir / "voice_profiles.json"
        self.embeddings_file = self.novel_dir / "embeddings.pkl"
        self.metadata_file = self.novel_dir / "metadata.json"

        # In-memory storage
        self.voice_profiles = {}
        self.embeddings = {}
        self.metadata = {
            'novel_id': self.novel_id,
            'novel_title': self.novel_title,
            'created_at': datetime.now().isoformat(),
            'last_updated': datetime.now().isoformat(),
            'chapters_processed': [],
            'character_count': 0,
            'version': '2.0'
        }

        # Load existing profiles if available
        self._load_profiles()

        logging.info(f"Voice Profile Manager initialized for: {self.novel_title}")
        logging.info(f"  Novel ID: {self.novel_id}")
        logging.info(f"  Existing characters: {len(self.voice_profiles)}")

    def _generate_novel_id(self, title: str) -> str:
        """Generate unique ID from novel title"""
        # Create hash from title
        title_clean = title.lower().strip().replace(' ', '_')
        hash_suffix = hashlib.md5(title.encode()).hexdigest()[:8]
        return f"{title_clean}_{hash_suffix}"

    def _load_profiles(self):
        """Load existing voice profiles from disk"""
        try:
            # Load metadata
            if self.metadata_file.exists():
                with open(self.metadata_file, 'r') as f:
                    self.metadata = json.load(f)
                logging.info(f"Loaded metadata for {self.novel_title}")

            # Load voice profiles
            if self.profile_file.exists():
                with open(self.profile_file, 'r') as f:
                    profiles_data = json.load(f)

                # Convert dict back to EnhancedVoiceProfile objects
                for char_name, profile_dict in profiles_data.items():
                    self.voice_profiles[char_name] = self._dict_to_profile(profile_dict)

                logging.info(f"Loaded {len(self.voice_profiles)} voice profiles")

            # Load embeddings
            if self.embeddings_file.exists():
                with open(self.embeddings_file, 'rb') as f:
                    self.embeddings = pickle.load(f)
                logging.info(f"Loaded embeddings for {len(self.embeddings)} characters")

        except Exception as e:
            logging.warning(f"Could not load existing profiles: {e}")
            logging.info("Starting with fresh profiles")

    def _dict_to_profile(self, profile_dict: Dict) -> EnhancedVoiceProfile:
        """Convert dictionary to EnhancedVoiceProfile object"""
        profile = EnhancedVoiceProfile(
            character_name=profile_dict['character_name'],
            voice_id=profile_dict['voice_id'],
            voice_description=profile_dict.get('voice_description', ''),
            gender=profile_dict.get('gender', 'neutral'),
            age_group=profile_dict.get('age_group', 'adult'),
            accent=profile_dict.get('accent', 'neutral'),
            audio_sample_path=profile_dict.get('audio_sample_path'),
            tts_speaker_id=profile_dict.get('tts_speaker_id')
        )

        # Load embeddings if available
        if profile_dict['character_name'] in self.embeddings:
            emb = self.embeddings[profile_dict['character_name']]
            profile.speaker_embedding = emb.get('speaker')
            profile.text_audio_embedding = emb.get('text_audio')
            profile.text_embedding = emb.get('text')

        return profile

    def _profile_to_dict(self, profile: EnhancedVoiceProfile) -> Dict:
        """Convert EnhancedVoiceProfile to dictionary for JSON serialization"""
        return {
            'character_name': profile.character_name,
            'voice_id': profile.voice_id,
            'voice_description': profile.voice_description,
            'gender': profile.gender,
            'age_group': profile.age_group,
            'accent': profile.accent,
            'audio_sample_path': profile.audio_sample_path,
            'tts_speaker_id': profile.tts_speaker_id
        }

    def save_profiles(self, voice_profiles: Dict[str, EnhancedVoiceProfile],
                     chapter_info: Dict = None):
        """
        Save voice profiles to disk

        Args:
            voice_profiles: Dictionary of character_name -> EnhancedVoiceProfile
            chapter_info: Optional metadata about the chapter (url, number, etc.)
        """
        try:
            # Update in-memory profiles
            for char_name, profile in voice_profiles.items():
                if char_name not in self.voice_profiles:
                    # New character
                    self.voice_profiles[char_name] = profile
                    logging.info(f"Added new character: {char_name}")
                else:
                    # Update existing (e.g., refined description)
                    existing = self.voice_profiles[char_name]
                    if profile.voice_description and not existing.voice_description:
                        existing.voice_description = profile.voice_description
                        logging.info(f"Updated description for: {char_name}")

                # Store embeddings separately
                self.embeddings[char_name] = {
                    'speaker': profile.speaker_embedding,
                    'text_audio': profile.text_audio_embedding,
                    'text': profile.text_embedding
                }

            # Update metadata
            if chapter_info:
                self.metadata['chapters_processed'].append({
                    'chapter_number': chapter_info.get('chapter_number'),
                    'chapter_url': chapter_info.get('url'),
                    'processed_at': datetime.now().isoformat(),
                    'new_characters': chapter_info.get('new_characters', [])
                })

            self.metadata['last_updated'] = datetime.now().isoformat()
            self.metadata['character_count'] = len(self.voice_profiles)

            # Save profiles (without embeddings, for readability)
            profiles_data = {
                char_name: self._profile_to_dict(profile)
                for char_name, profile in self.voice_profiles.items()
            }

            with open(self.profile_file, 'w') as f:
                json.dump(profiles_data, f, indent=2)

            # Save embeddings separately (binary, includes numpy arrays)
            with open(self.embeddings_file, 'wb') as f:
                pickle.dump(self.embeddings, f)

            # Save metadata
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2)

            logging.info(f"✓ Saved {len(self.voice_profiles)} voice profiles to disk")
            logging.info(f"  Location: {self.novel_dir}")

        except Exception as e:
            logging.error(f"Failed to save voice profiles: {e}")
            raise

    def load_profiles(self) -> Dict[str, EnhancedVoiceProfile]:
        """
        Load voice profiles from disk

        Returns:
            Dictionary of character_name -> EnhancedVoiceProfile
        """
        if not self.voice_profiles:
            self._load_profiles()

        return self.voice_profiles

    def get_profile(self, character_name: str) -> Optional[EnhancedVoiceProfile]:
        """Get voice profile for a specific character"""
        return self.voice_profiles.get(character_name)

    def has_character(self, character_name: str) -> bool:
        """Check if character already has a voice profile"""
        return character_name in self.voice_profiles

    def get_all_characters(self) -> List[str]:
        """Get list of all known characters"""
        return list(self.voice_profiles.keys())

    def get_metadata(self) -> Dict:
        """Get novel metadata"""
        return self.metadata

    def merge_new_characters(self, new_characters: Dict[str, int],
                            voice_manager) -> Dict[str, EnhancedVoiceProfile]:
        """
        Merge new characters from current chapter with existing profiles

        Args:
            new_characters: Dict of character_name -> voice_id from current chapter
            voice_manager: EnhancedVoiceEmbeddingManager instance

        Returns:
            Complete set of voice profiles (existing + new)
        """
        all_profiles = {}
        new_char_list = []

        for char_name, voice_id in new_characters.items():
            if self.has_character(char_name):
                # Use existing profile
                all_profiles[char_name] = self.get_profile(char_name)
                logging.info(f"Using existing profile for: {char_name}")
            else:
                # New character - will need profile creation
                new_char_list.append(char_name)
                logging.info(f"New character detected: {char_name}")

        return all_profiles, new_char_list

    def get_stats(self) -> Dict:
        """Get statistics about voice profiles"""
        return {
            'novel_title': self.novel_title,
            'novel_id': self.novel_id,
            'total_characters': len(self.voice_profiles),
            'chapters_processed': len(self.metadata['chapters_processed']),
            'created_at': self.metadata['created_at'],
            'last_updated': self.metadata['last_updated'],
            'character_names': list(self.voice_profiles.keys())
        }


class NovelSeriesDatabase:
    """Database to track multiple novels and their voice profiles"""

    def __init__(self):
        self.db_file = NOVEL_DATABASE_DIR / "novel_series_db.json"
        self.db_file.parent.mkdir(parents=True, exist_ok=True)

        self.novels = {}
        self._load_database()

    def _load_database(self):
        """Load novel database from disk"""
        if self.db_file.exists():
            try:
                with open(self.db_file, 'r') as f:
                    self.novels = json.load(f)
                logging.info(f"Loaded database with {len(self.novels)} novels")
            except Exception as e:
                logging.warning(f"Could not load novel database: {e}")
                self.novels = {}

    def _save_database(self):
        """Save novel database to disk"""
        try:
            with open(self.db_file, 'w') as f:
                json.dump(self.novels, f, indent=2)
        except Exception as e:
            logging.error(f"Failed to save novel database: {e}")

    def register_novel(self, novel_id: str, novel_title: str, metadata: Dict = None):
        """Register a novel in the database"""
        if novel_id not in self.novels:
            self.novels[novel_id] = {
                'title': novel_title,
                'novel_id': novel_id,
                'registered_at': datetime.now().isoformat(),
                'metadata': metadata or {}
            }
            self._save_database()
            logging.info(f"Registered novel: {novel_title} ({novel_id})")

    def get_novel_id_by_title(self, title: str) -> Optional[str]:
        """Find novel ID by title (fuzzy match)"""
        title_lower = title.lower()
        for novel_id, info in self.novels.items():
            if title_lower in info['title'].lower():
                return novel_id
        return None

    def list_novels(self) -> List[Dict]:
        """List all registered novels"""
        return [
            {
                'novel_id': novel_id,
                'title': info['title'],
                'registered_at': info['registered_at']
            }
            for novel_id, info in self.novels.items()
        ]


def main():
    """Test the voice profile manager"""
    logging.basicConfig(level=logging.INFO)

    # Example: Create manager for a novel
    manager = NovelVoiceProfileManager(
        novel_title="Absolute Resonance"
    )

    print("\n" + "="*80)
    print("Voice Profile Manager Test")
    print("="*80)

    # Display stats
    stats = manager.get_stats()
    print(f"\nNovel: {stats['novel_title']}")
    print(f"Novel ID: {stats['novel_id']}")
    print(f"Characters: {stats['total_characters']}")
    print(f"Chapters processed: {stats['chapters_processed']}")

    if stats['character_names']:
        print(f"\nKnown characters:")
        for name in stats['character_names']:
            print(f"  - {name}")

    print("="*80)


if __name__ == "__main__":
    main()
