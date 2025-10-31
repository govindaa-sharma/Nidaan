# train_disease_model_transfer.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
import argparse, os, json

# Parse crop name
parser = argparse.ArgumentParser()
parser.add_argument("--crop", required=True)
args = parser.parse_args()
crop = args.crop

# Paths
data_dir = f"data/{crop}"
model_dir = "models"
label_map_dir = "inference/label_maps"
os.makedirs(model_dir, exist_ok=True)
os.makedirs(label_map_dir, exist_ok=True)

# Image Preprocessing
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    data_dir, target_size=(224, 224), batch_size=32, subset='training'
)
val_gen = datagen.flow_from_directory(
    data_dir, target_size=(224, 224), batch_size=32, subset='validation'
)

# Load MobileNetV2 Pretrained Base
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False

# Build Model
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(train_gen.num_classes, activation='softmax')
])

# Compile
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    verbose=1
)

# Save model
model.save(os.path.join(model_dir, f"{crop}_disease_model_transfer.h5"))

# Save label map
label_map = {v: k for k, v in train_gen.class_indices.items()}
with open(os.path.join(label_map_dir, f"{crop}_labels_transfer.json"), 'w') as f:
    json.dump(label_map, f)

print(f"✅ {crop.capitalize()} disease model trained and saved successfully.")
