from flask import Flask, request, jsonify
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import io
from PIL import Image

# ── App Setup ──────────────────────────────────────────────
app = Flask(__name__)

# ── Configuration ──────────────────────────────────────────
MODEL_PATH  = "model.h5"
IMG_SIZE    = 160
CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

# ── Load Model ─────────────────────────────────────────────
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# ── Helper Function ────────────────────────────────────────
def preprocess_image(img_bytes):
    img       = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img       = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# ── Routes ─────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message"  : "Intel Image Classification API",
        "model"    : "MobileNetV2",
        "classes"  : CLASS_NAMES,
        "endpoint" : "/predict"
    })

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    img_file  = request.files["image"]
    img_bytes = img_file.read()

    img_array   = preprocess_image(img_bytes)
    predictions = model.predict(img_array, verbose=0)
    class_index = int(np.argmax(predictions))
    class_name  = CLASS_NAMES[class_index]
    confidence  = float(np.max(predictions)) * 100

    return jsonify({
        "predicted_class" : class_name,
        "confidence"      : f"{confidence:.2f}%",
        "all_scores"      : {
            CLASS_NAMES[i]: f"{float(predictions[0][i])*100:.2f}%"
            for i in range(len(CLASS_NAMES))
        }
    })

# ── Run ────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
