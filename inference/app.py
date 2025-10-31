# inference/app.py
from flask import Flask, request, jsonify
import tensorflow as tf, numpy as np, os, hashlib
from inference_utils import *

app = Flask(__name__)

# Load crop model & labels
CROP_MODEL = tf.keras.models.load_model("../models/crop_classifier.h5")
CROP_LABELS = load_labels("label_maps/crop_labels.json")
REMEDY_DF = load_remedies("../remedies/remedies.csv")

MODEL_CACHE, LABEL_CACHE = {}, {}

def load_disease_model(crop):
    crop = crop.lower()
    if crop in MODEL_CACHE:
        return MODEL_CACHE[crop], LABEL_CACHE[crop]
    mpath = f"../models/{crop}_disease_model.h5"
    lpath = f"label_maps/{crop}_labels.json"
    if not os.path.exists(mpath):
        return None, None
    MODEL_CACHE[crop] = tf.keras.models.load_model(mpath)
    LABEL_CACHE[crop] = load_labels(lpath)
    return MODEL_CACHE[crop], LABEL_CACHE[crop]

@app.route("/predict", methods=["POST"])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "no image"}), 400
    img_bytes = request.files['image'].read()
    img_bgr = read_image_bytes(img_bytes)

    # Quality check
    ok, blur_val = image_quality(img_bgr)
    pre = preprocess(img_bgr)

    # Crop prediction
    crop_pred = predict_tta(CROP_MODEL, pre)
    crop_idx = int(np.argmax(crop_pred))
    crop_name = CROP_LABELS[crop_idx]
    crop_conf = float(crop_pred[crop_idx])

    # Load disease model for this crop
    dmodel, dlabs = load_disease_model(crop_name)
    if dmodel is None:
        return jsonify({"crop": crop_name, "message": "no disease model found"}), 200

    d_pred = predict_tta(dmodel, pre)
    d_idx = int(np.argmax(d_pred))
    disease_name = dlabs[d_idx]
    d_conf = float(d_pred[d_idx])

    # Remedy lookup
    remedy = find_remedy(REMEDY_DF, crop_name, disease_name)

    response = {
        "crop": crop_name,
        "crop_conf": crop_conf,
        "disease": disease_name,
        "disease_conf": d_conf,
        "remedy": remedy,
        "image_quality_ok": ok,
        "blur_value": blur_val,
        "hash": hashlib.sha256(img_bytes).hexdigest()
    }

    # Handle low confidence or poor quality
    if crop_conf < 0.6 or d_conf < 0.6 or not ok:
        response["flag"] = "low_confidence"
        response["suggestion"] = "Please retake photo in better lighting or focus."

    return jsonify(response)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
