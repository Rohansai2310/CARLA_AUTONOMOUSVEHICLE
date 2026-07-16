import os
import glob
import random
import h5py
import numpy as np

from tensorflow.keras.utils import Sequence

from config import *
from preprocess import preprocess
from augment import augment


class CarlaDataGenerator(Sequence):

    def __init__(
        self,
        folder_path,
        batch_size=BATCH_SIZE,
        shuffle=True,
        training=True
    ):

        self.folder_path = folder_path
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.training = training

        self.files = sorted(
            glob.glob(os.path.join(folder_path, "*.h5"))
        )

        self.open_files = {}

        self.samples = []

        print("=" * 60)
        print("Scanning Dataset")
        print("=" * 60)

        for file in self.files:

            try:

                h5 = h5py.File(file, "r")

                self.open_files[file] = h5

                total = h5["rgb"].shape[0]

                for i in range(total):

                    self.samples.append((file, i))

            except Exception as e:

                print("Skipping :", file)

                print(e)

        print()

        print("Folder :", folder_path)

        print("Files :", len(self.open_files))

        print("Samples :", len(self.samples))

        print("=" * 60)

        self.on_epoch_end()

    def __len__(self):

        return int(np.ceil(len(self.samples) / self.batch_size))

    def on_epoch_end(self):

        if self.shuffle:

            random.shuffle(self.samples)

    def __getitem__(self, idx):

        batch = self.samples[
            idx * self.batch_size:
            (idx + 1) * self.batch_size
        ]

        images = []

        steering = []

        for file, index in batch:

            h5 = self.open_files[file]

            image = h5["rgb"][index]

            target = h5["targets"][index]

            angle = target[STEERING_INDEX]

            if self.training:

                image, angle = augment(image, angle)

            image = preprocess(image)

            images.append(image)

            steering.append(angle)

        return (

            np.asarray(images, dtype=np.float32),

            np.asarray(steering, dtype=np.float32)

        )

    def close(self):

        for file in self.open_files:

            self.open_files[file].close()