import tensorflow as tf
import common


def dense_model(vectorizer):
    inputs = tf.keras.layers.Input(shape=(), dtype=tf.string)

    x = vectorizer(inputs)

    x = tf.keras.layers.Embedding(
        input_dim=common.max_tokens,
        output_dim=common.embedding_dim,
        mask_zero=True
    )(x)

    x = tf.keras.layers.GlobalAveragePooling1D()(x)

    x = tf.keras.layers.Dense(
        units=64,
        activation='relu'
    )(x)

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
        name='dense'
    )
