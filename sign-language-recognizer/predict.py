# Real-time webcam prediction using the saved model
import cv2
import tensorflow as tf
import numpy as np
import json

MODEL_PATH = "models/cnn_model.h5"
CI_PATH = "models/class_indices.json"
IMG_SIZE = (64,64)

model = tf.keras.models.load_model(MODEL_PATH)
with open(CI_PATH,"r") as f:
    class_indices = json.load(f)
inv_map = {v:k for k,v in class_indices.items()}

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    # flip and resize
    frame = cv2.flip(frame,1)
    # For better detection, crop center region
    h,w,_ = frame.shape
    cx, cy = w//2, h//2
    side = min(h,w)//2
    x1, y1 = cx-side//2, cy-side//2
    roi = frame[y1:y1+side, x1:x1+side]
    img = cv2.resize(roi, IMG_SIZE)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    preds = model.predict(img)
    label_idx = np.argmax(preds[0])
    label = inv_map.get(label_idx, "?")
    conf = preds[0][label_idx]
    # overlay
    cv2.rectangle(frame, (x1,y1), (x1+side, y1+side), (0,255,0), 2)
    cv2.putText(frame, f"{label} ({conf:.2f})", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
    cv2.imshow("Sign Language Recognizer", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
