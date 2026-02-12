import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# -----------------------
# PATHS (your exact ones)
# -----------------------
MODEL_PATH = r"C:\Users\Nithi\Downloads\results_maturity\best_model.keras"
IMAGE_PATH = r"C:\Users\Nithi\OneDrive\Desktop\Documents\IMG20200713141604.jpg"

IMG_SIZE = (224, 224)

# Class names (must match training order exactly)
CLASS_NAMES = [
    "Stage_0 (Unripe)",
    "Stage_1 (Early Ripe)",
    "Stage_2 (Partially Ripe)",
    "Stage_3 (Ripe)"
]

# -----------------------
# Load model
# -----------------------
model = keras.models.load_model(MODEL_PATH)
print("[INFO] Model loaded successfully")

# -----------------------
# Load & preprocess image
# (you used rescale=1./255 in training)
# -----------------------
img = image.load_img(IMAGE_PATH, target_size=IMG_SIZE)
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# -----------------------
# Predict
# -----------------------
preds = model.predict(img_array, verbose=0)[0]
pred_idx = np.argmax(preds)
confidence = preds[pred_idx]

# -----------------------
# Print results
# -----------------------
print("\nPrediction Probabilities")
print("------------------------")
for i, score in enumerate(preds):
    print(f"{CLASS_NAMES[i]:25s} : {score:.4f}")

print("\nFINAL RESULT")
print("------------")
print(f"Predicted Stage : {CLASS_NAMES[pred_idx]}")
print(f"Confidence      : {confidence * 100:.2f}%")

# -----------------------
# Show image
# -----------------------
plt.imshow(img)
plt.title(f"{CLASS_NAMES[pred_idx]} ({confidence*100:.2f}%)")
plt.axis("off")
plt.show()
