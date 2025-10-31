# inference/inference_utils.py
import cv2, numpy as np, pandas as pd, json, tensorflow as tf

IMG_SIZE = (224, 224)

def read_image_bytes(img_bytes):
    arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

# Image enhancement & resizing
def preprocess(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(2.0, (8,8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl,a,b))
    img_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    img_rgb = cv2.resize(img_rgb, IMG_SIZE)
    img_rgb = img_rgb.astype("float32") / 255.0
    return img_rgb

# Image blur detection
def image_quality(img_bgr, thresh=100):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur_val = cv2.Laplacian(gray, cv2.CV_64F).var()
    return (blur_val >= thresh, blur_val)

# Test-Time Augmentation
def tta(img_rgb):
    imgs = [img_rgb, np.fliplr(img_rgb), np.flipud(img_rgb)]
    return np.array(imgs)

def predict_tta(model, img_rgb):
    preds = model.predict(tta(img_rgb))
    return preds.mean(axis=0)

# Remedies
def load_remedies(path="../remedies/remedies.csv"):
    return pd.read_csv(path)

def find_remedy(df, crop, disease):
    q = df[(df.crop.str.lower() == crop.lower()) & (df.disease.str.lower() == disease.lower())]
    if q.empty:
        return {"remedy": "No remedy found", "organic": "-", "severity": "-"}
    r = q.iloc[0]
    return {"remedy": r.remedy_text, "organic": r.organic_alternatives, "severity": r.severity}

def load_labels(path):
    with open(path) as f:
        return json.load(f)
