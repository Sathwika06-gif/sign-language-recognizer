# Train a small CNN for ASL alphabet (A-Z). Expect data in data/asl_alphabet/<letter>/*.jpg
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import os

DATA_DIR = "data/asl_alphabet"  # each subfolder A, B, C... contains images
IMG_SIZE = (64,64)
BATCH = 32
EPOCHS = 15
MODEL_OUT = "models/cnn_model.h5"

def build_model(num_classes):
    model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE,3)),
        layers.Conv2D(32, (3,3), activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train():
    # Use ImageDataGenerator to load from folders
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2,
                                 horizontal_flip=True, rotation_range=10)
    train_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH, subset='training')
    val_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH, subset='validation')
    num_classes = train_gen.num_classes
    model = build_model(num_classes)
    model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_OUT)
    # Save class indices
    import json
    with open("models/class_indices.json","w") as f:
        json.dump(train_gen.class_indices, f)
    print("Saved model to", MODEL_OUT)

if __name__ == "__main__":
    train()
