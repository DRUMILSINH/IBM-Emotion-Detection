# Emotion Detection Microservice

Small Flask microservice that detects emotions in text by calling the Watson NLP EmotionPredict endpoint.

## Project Structure

```text
Emotion-Detect/
|-- EmotionDetection/
|   |-- __init__.py
|   `-- emotion_detection.py
|-- templates/
|   `-- index.html
|-- server.py
|-- test_emotion_detection.py
|-- requirements.txt
`-- README.md
```

## Local Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Flask app:

```bash
python server.py
```

4. Open:

```text
http://localhost:5000
```

## Run Tests

```bash
python -m unittest -v
```
