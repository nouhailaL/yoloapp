from flask import Flask, render_template, request, jsonify
import torch
from PIL import Image
import io

app = Flask(__name__)

# Load YOLOv5 model (downloads if not cached)
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', trust_repo=True)
model.eval()  # Set model to evaluation mode

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/scan', methods=['POST'])
def scan():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']

    try:
        image = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({'error': 'Invalid image format'}), 400

    # Run inference
    results = model(image)
    predictions = results.pandas().xyxy[0].to_dict(orient="records")

    return jsonify(predictions)

if __name__ == '__main__':
    app.run(debug=True)
