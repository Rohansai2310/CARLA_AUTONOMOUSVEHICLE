import cv2
import random
import numpy as np


def random_flip(image, steering):

    if random.random() < 0.5:

        image = cv2.flip(image, 1)

        steering = -steering

    return image, steering


def random_brightness(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    factor = 0.5 + np.random.uniform()

    hsv = hsv.astype(np.float32)

    hsv[:, :, 2] *= factor

    hsv[:, :, 2] = np.clip(
        hsv[:, :, 2],
        0,
        255
    )

    hsv = hsv.astype(np.uint8)

    return cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2RGB
    )


def random_shadow(image):

    h, w = image.shape[:2]

    x1 = random.randint(0, w)

    x2 = random.randint(0, w)

    mask = np.zeros_like(image)

    polygon = np.array(
        [
            [x1, 0],
            [x2, h],
            [w, h],
            [w, 0]
        ]
    )

    cv2.fillPoly(mask, [polygon], (50, 50, 50))

    image = cv2.addWeighted(
        image,
        1.0,
        mask,
        0.35,
        0
    )

    return image


def random_translate(image, steering):

    tx = np.random.uniform(-30, 30)

    ty = np.random.uniform(-10, 10)

    steering += tx * 0.002

    matrix = np.float32(
        [
            [1, 0, tx],
            [0, 1, ty]
        ]
    )

    image = cv2.warpAffine(
        image,
        matrix,
        (image.shape[1], image.shape[0])
    )

    return image, steering


def augment(image, steering):

    image, steering = random_flip(
        image,
        steering
    )

    image = random_brightness(image)

    image = random_shadow(image)

    image, steering = random_translate(
        image,
        steering
    )

    return image, steering