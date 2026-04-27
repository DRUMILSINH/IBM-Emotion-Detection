"""Flask web server for emotion detection."""

from flask import Flask, render_template, request

from EmotionDetection import emotion_detector

app = Flask(__name__, template_folder="templates")


def _format_success_response(result: dict) -> str:
    """Format a valid emotion detector response for client display."""
    return (
        "For the given statement, the system response is "
        f"'anger': {result['anger']}, "
        f"'disgust': {result['disgust']}, "
        f"'fear': {result['fear']}, "
        f"'joy': {result['joy']} and "
        f"'sadness': {result['sadness']}. "
        f"The dominant emotion is {result['dominant_emotion']}."
    )


@app.route("/")
def index():
    """Render the home page."""
    return render_template("index.html")


@app.route("/emotionDetector", methods=["GET"])
def detect_emotion():
    """Detect emotion from request text and return formatted response."""
    text_to_analyze = request.args.get("textToAnalyze", "")
    detection_result = emotion_detector(text_to_analyze)

    if detection_result["dominant_emotion"] is None:
        return "Invalid text! Please try again!"

    return _format_success_response(detection_result)


if __name__ == "__main__":
    app.run(host="localhost", port=5000)
