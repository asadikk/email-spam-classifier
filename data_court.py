import tensorflow as tf
import numpy as np

def court():

    data = np.load('numpy_arrays.npz', allow_pickle=True)

    X_train = data['X_train']
    X_valid = data['X_valid']
    X_test = data['X_test']
    y_train = data['y_train']
    y_valid = data['y_valid']
    y_test = data['y_test']

    train_set = tf.data.Dataset.from_tensor_slices(
        (
            X_train,
            {
                'spam': y_train
            }
        )
    )

    valid_set = tf.data.Dataset.from_tensor_slices(
        (
            X_valid,
            {
                'spam': y_valid
            }
        )
    )

    test_set = tf.data.Dataset.from_tensor_slices(
        (
            X_test,
            {
                'spam': y_test
            }
        )
    )

    train_set = (
        train_set
        .shuffle(buffer_size=5_000)
        .batch(batch_size=64)
        .prefetch(tf.data.AUTOTUNE)
    )

    valid_set = (
        valid_set
        .batch(batch_size=64)
        .prefetch(tf.data.AUTOTUNE)
    )

    test_set = (
        test_set
        .batch(batch_size=64)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_set, valid_set, test_set