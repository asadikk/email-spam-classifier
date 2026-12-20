import argparse
import tensorflow as tf
import common


def predict(texts, model_name):
    model = tf.keras.models.load_model(
        common.runs_path / model_name / 'best.keras'
    )

    probabilities = model.predict(
        tf.constant(texts),
        verbose=0
    )['spam'].flatten()

    return probabilities


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('texts', nargs='+')
    parser.add_argument(
        '--model',
        default='dense',
        choices=['dense', 'conv1d', 'lstm', 'gru']
    )
    args = parser.parse_args()

    for text, probability in zip(args.texts, predict(args.texts, args.model)):
        label = 'spam' if probability >= common.threshold else 'not spam'

        print(f'{label} ({probability:.4f}): {text[:60]}')
