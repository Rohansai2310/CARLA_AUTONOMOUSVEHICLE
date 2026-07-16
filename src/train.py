import os
import matplotlib.pyplot as plt

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)

from dataset import CarlaDataGenerator
from model import build_model
from config import *

# ============================================================
# DATASET
# ============================================================

print("=" * 60)
print("Loading Dataset")
print("=" * 60)

train_generator = CarlaDataGenerator(
    TRAIN_DIR,
    batch_size=BATCH_SIZE,
    shuffle=True,
    training=True
)

val_generator = CarlaDataGenerator(
    VAL_DIR,
    batch_size=BATCH_SIZE,
    shuffle=False,
    training=False
)

# ============================================================
# MODEL
# ============================================================

print("=" * 60)
print("Building Model")
print("=" * 60)

model = build_model()

model.summary()

# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    filepath=BEST_MODEL,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

csv_logger = CSVLogger(
    os.path.join(LOG_DIR, "training_log.csv")
)

callbacks = [
    checkpoint,
    early_stop,
    reduce_lr,
    csv_logger
]

# ============================================================
# TRAIN
# ============================================================

print("=" * 60)
print("Training Started")
print("=" * 60)

history = model.fit(

    train_generator,

    validation_data=val_generator,

    epochs=EPOCHS,

    callbacks=callbacks,

    verbose=1

)

# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(BEST_MODEL)

print()

print("=" * 60)
print("Training Finished")
print("Model Saved")
print("=" * 60)

# ============================================================
# LOSS GRAPH
# ============================================================

plt.figure(figsize=(10,5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Training vs Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.savefig(
    os.path.join(
        PLOT_DIR,
        "loss_curve.png"
    )
)

plt.close()

# ============================================================
# MAE GRAPH
# ============================================================

plt.figure(figsize=(10,5))

plt.plot(
    history.history["mae"],
    label="Training MAE"
)

plt.plot(
    history.history["val_mae"],
    label="Validation MAE"
)

plt.title("Training vs Validation MAE")

plt.xlabel("Epoch")

plt.ylabel("MAE")

plt.legend()

plt.grid(True)

plt.savefig(
    os.path.join(
        PLOT_DIR,
        "mae_curve.png"
    )
)

plt.close()

print()

print("Loss graph saved.")

print("MAE graph saved.")

print()

print("Done.")
train_generator.close()
val_generator.close()