import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout,
    RepeatVector,
    TimeDistributed,
)


def build_lstm_seq2seq(input_timesteps, input_features, output_timesteps):
    """
    Builds an encoder-decoder LSTM model.

    Input shape : (batch, 72, features)
    Output shape: (batch, 24)
    """

    # -------------------------------
    # Encoder
    # -------------------------------
    encoder_inputs = Input(shape=(input_timesteps, input_features))
    encoder_lstm = LSTM(64, return_sequences=False, name="encoder_lstm")
    encoder_output = encoder_lstm(encoder_inputs)

    encoder_output = Dropout(0.2, name="encoder_dropout")(encoder_output)

    # -------------------------------
    # Decoder
    # -------------------------------
    decoder_inputs = RepeatVector(output_timesteps)(encoder_output)

    decoder_lstm = LSTM(
        64, return_sequences=True, name="decoder_lstm"
    )
    decoder_output = decoder_lstm(decoder_inputs)

    decoder_output = Dropout(0.2, name="decoder_dropout")(decoder_output)

    # -------------------------------
    # Dense output
    # -------------------------------
    decoder_dense = TimeDistributed(Dense(1))
    decoder_output = decoder_dense(decoder_output)

    # -------------------------------
    # Model
    # -------------------------------
    model = Model(inputs=encoder_inputs, outputs=decoder_output)

    # Convert output from (batch, 24, 1) → (batch, 24)
    model = tf.keras.Sequential(
        [
            model,
            tf.keras.layers.Reshape((output_timesteps,)),
        ]
    )

    return model
