import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

from dataset import CarlaDataGenerator
from config import *
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "checkpoints", "best_model.keras")

TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "AgentHuman", "SeqTrain")

VAL_DIR = os.path.join(BASE_DIR, "dataset", "AgentHuman", "SeqVal")

# Allow loading Lambda layer
tf.keras.config.enable_unsafe_deserialization()

print("=" * 60)
print("Loading Model...")
print("=" * 60)

model = load_model(
    MODEL_PATH,
    safe_mode=False,
    compile=False
)

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

print(model.summary())

print()

print("=" * 60)
print("Loading Validation Dataset...")
print("=" * 60)

val_generator = CarlaDataGenerator(
    VAL_DIR,
    shuffle=False
)

print()

print("=" * 60)
print("Evaluating Model...")
print("=" * 60)

loss, mae = model.evaluate(
    val_generator,
    verbose=1
)

rmse = np.sqrt(loss)

print()
print("=" * 60)
print("Evaluation Results")
print("=" * 60)
print(f"Validation Loss : {loss:.6f}")
print(f"Validation MAE  : {mae:.6f}")
print(f"Validation RMSE : {rmse:.6f}")
print("=" * 60)