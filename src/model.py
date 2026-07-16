from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import Lambda
from tensorflow.keras.layers import Input

from tensorflow.keras.optimizers import Adam

from config import *


def build_model():

    model = Sequential()

    model.add(Input(shape=INPUT_SHAPE))

    # --------------------------------------------------------
    # Normalization Layer
    # --------------------------------------------------------

    model.add(
        Lambda(lambda x: x)
    )

    # --------------------------------------------------------
    # Convolution Block 1
    # --------------------------------------------------------

    model.add(
        Conv2D(
            filters=24,
            kernel_size=(5,5),
            strides=(2,2),
            activation='elu'
        )
    )

    # --------------------------------------------------------

    model.add(
        Conv2D(
            filters=36,
            kernel_size=(5,5),
            strides=(2,2),
            activation='elu'
        )
    )

    # --------------------------------------------------------

    model.add(
        Conv2D(
            filters=48,
            kernel_size=(5,5),
            strides=(2,2),
            activation='elu'
        )
    )

    # --------------------------------------------------------

    model.add(
        Conv2D(
            filters=64,
            kernel_size=(3,3),
            activation='elu'
        )
    )

    # --------------------------------------------------------

    model.add(
        Conv2D(
            filters=64,
            kernel_size=(3,3),
            activation='elu'
        )
    )

    # --------------------------------------------------------

    model.add(Flatten())

    # --------------------------------------------------------

    model.add(
        Dense(
            100,
            activation='elu'
        )
    )

    model.add(Dropout(0.5))

    # --------------------------------------------------------

    model.add(
        Dense(
            50,
            activation='elu'
        )
    )

    # --------------------------------------------------------

    model.add(
        Dense(
            10,
            activation='elu'
        )
    )

    # --------------------------------------------------------

    model.add(
        Dense(
            1,
            activation='linear'
        )
    )

    # --------------------------------------------------------

    model.compile(

        optimizer=Adam(
            learning_rate=LEARNING_RATE
        ),

        loss='mse',

        metrics=['mae']

    )

    return model


if __name__ == "__main__":

    model = build_model()

    model.summary()