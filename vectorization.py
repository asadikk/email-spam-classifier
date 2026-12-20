import tensorflow as tf
from data_court import court


def vectorizer():
    train_set, valid_set, _ = court()

    X_train = train_set.map(lambda X, y: X)

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=20_000,
        output_mode='int',
        output_sequence_length=200
    )

    vectorizer.adapt(X_train)

    return vectorizer

