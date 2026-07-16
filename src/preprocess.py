import cv2
import numpy as np

from config import *


def normalize(image):
    image = image.astype(np.float32)
    image /= 255.0
    return image


def crop(image):
    """
    Crop unnecessary sky/dashboard if required.

    Current AgentHuman images are already suitable,
    so this function simply returns the image.
    """
    return image


def resize(image):

    image = cv2.resize(
        image,
        (IMAGE_WIDTH, IMAGE_HEIGHT)
    )

    return image


def rgb(image):

    """
    Ensures RGB ordering.
    """

    return image


def preprocess(image):

    image = crop(image)

    image = resize(image)

    image = rgb(image)

    image = normalize(image)

    return image


if __name__ == "__main__":

    dummy = np.random.randint(
        0,
        255,
        (88, 200, 3),
        dtype=np.uint8
    )

    output = preprocess(dummy)

    print("Input :", dummy.shape)

    print("Output :", output.shape)

    print("Min :", output.min())

    print("Max :", output.max())