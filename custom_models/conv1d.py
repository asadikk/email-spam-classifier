import tensorflow as tf
import common


def conv1d_model(vectorizer):
    inputs = tf.keras.layers.Input(shape=(), dtype=tf.string)

    x = vectorizer(inputs)

    x = tf.keras.layers.Embedding(
        input_dim=common.max_tokens,
        output_dim=common.embedding_dim
    )(x)

    x = tf.keras.layers.Conv1D(
        filters=64,
        kernel_size=5,
        padding='same',
        activation='relu'
    )(x)

    x = tf.keras.layers.MaxPooling1D()(x)

    x = tf.keras.layers.Conv1D(
        filters=128,
        kernel_size=5,
        padding='same',
        activation='relu'
    )(x)

    x = tf.keras.layers.GlobalMaxPooling1D()(x)

    x = tf.keras.layers.Dropout(rate=0.3)(x)

    outputs = tf.keras.layers.Dense(
        units=1,
        activation='sigmoid',
        name='spam'
    )(x)

    return tf.keras.Model(
        inputs=inputs,
        outputs={
            'spam': outputs
        },
        name='conv1d'
    )
