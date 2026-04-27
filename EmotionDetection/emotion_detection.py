"""Core emotion detection logic for the Watson NLP integration."""

from typing import Optional

import requests

EMOTION_API_URL = (
    "https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/"
    "NlpService/EmotionPredict"
)
EMOTION_MODEL_HEADER = {
    "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock",
}
REQUEST_TIMEOUT_SECONDS = 10
EMOTION_KEYS = ("anger", "disgust", "fear", "joy", "sadness")


def _invalid_response() -> dict[str, Optional[float | str]]:
    """Build the standard invalid response payload used across the module."""
    return {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None,
    }


def _extract_emotion_scores(api_response: dict) -> Optional[dict[str, float]]:
    """Extract emotion scores from the Watson API JSON response."""
    try:
        emotion_data = api_response["emotionPredictions"][0]["emotion"]
    except (KeyError, IndexError, TypeError):
        return None

    return {emotion: float(emotion_data.get(emotion, 0.0)) for emotion in EMOTION_KEYS}


def emotion_detector(text_to_analyse: str) -> dict[str, Optional[float | str]]:
    """Analyze text and return emotion scores plus the dominant emotion."""
    if not text_to_analyse or not text_to_analyse.strip():
        return _invalid_response()

    payload = {"raw_document": {"text": text_to_analyse}}

    try:
        response = requests.post(
            EMOTION_API_URL,
            headers=EMOTION_MODEL_HEADER,
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        return _invalid_response()

    if response.status_code in (400, 500):
        return _invalid_response()

    if response.status_code != 200:
        return _invalid_response()

    try:
        response_payload = response.json()
    except ValueError:
        return _invalid_response()

    emotion_scores = _extract_emotion_scores(response_payload)
    if emotion_scores is None:
        return _invalid_response()

    dominant_emotion = max(emotion_scores, key=emotion_scores.get)
    return {**emotion_scores, "dominant_emotion": dominant_emotion}
