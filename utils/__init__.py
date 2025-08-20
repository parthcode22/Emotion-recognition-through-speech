# utils/__init__.py
"""
Utilities package for the Speech Emotion Recognition system
"""

from .emoji_mapping import EmotionEmojiMapper, get_emotion_emoji

__all__ = ['EmotionEmojiMapper', 'get_emotion_emoji']