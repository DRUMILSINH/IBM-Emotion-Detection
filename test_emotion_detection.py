"""Unit tests for emotion detection behavior."""

import unittest

from EmotionDetection import emotion_detector


class TestEmotionDetection(unittest.TestCase):
    """Test cases for the `emotion_detector` function."""

    def _assert_dominant_emotion(self, statement: str, expected_emotion: str):
        """Assert that a given statement maps to the expected emotion."""
        response = emotion_detector(statement)
        self.assertEqual(response["dominant_emotion"], expected_emotion)

    def test_dominant_emotion_joy(self):
        """Validate joy prediction."""
        self._assert_dominant_emotion("I am glad this happened", "joy")

    def test_dominant_emotion_anger(self):
        """Validate anger prediction."""
        self._assert_dominant_emotion("I am really mad about this", "anger")

    def test_dominant_emotion_disgust(self):
        """Validate disgust prediction."""
        self._assert_dominant_emotion(
            "I feel just disgusted hearing about this",
            "disgust",
        )

    def test_dominant_emotion_sadness(self):
        """Validate sadness prediction."""
        self._assert_dominant_emotion("I am so sad about this", "sadness")

    def test_dominant_emotion_fear(self):
        """Validate fear prediction."""
        self._assert_dominant_emotion(
            "I am really afraid that this will happen",
            "fear",
        )


if __name__ == "__main__":
    unittest.main()
