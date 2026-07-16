import random
import h5py
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt

from preprocess import preprocess
from config import *
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "checkpoints", "best_model.keras")

TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "AgentHuman", "SeqTrain")

VAL_DIR = os.path.join(BASE_DIR, "dataset", "AgentHuman", "SeqVal")

# Allow Lambda layer loading
tf.keras.config.enable_unsafe_deserialization()

print("=" * 60)
print("Loading Model...")
print("=" * 60)

model = tf.keras.models.load_model(
    MODEL_PATH,
    safe_mode=False,
    compile=False
)

# Pick a random validation file
import glob
files = glob.glob(VAL_DIR + "/*.h5")

file = random.choice(files)

with h5py.File(file, "r") as f:

    total = f["rgb"].shape[0]

    index = random.randint(0, total - 1)

    image = f["rgb"][index]

    target = f["targets"][index]

    actual_angle = target[STEERING_INDEX]

image_input = preprocess(image)

prediction = model.predict(
    np.expand_dims(image_input, axis=0),
    verbose=0
)

predicted_angle = prediction[0][0]

print()

print("=" * 60)

print("Ground Truth Steering :", actual_angle)

print("Predicted Steering    :", predicted_angle)

print("Difference            :", abs(actual_angle - predicted_angle))

print("=" * 60)

plt.figure(figsize=(8,4))

plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

plt.title(
    f"GT={actual_angle:.3f}   Pred={predicted_angle:.3f}"
)

plt.axis("off")

plt.show()