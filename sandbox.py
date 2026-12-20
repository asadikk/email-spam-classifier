import tensorflow as tf
import pandas as pd
import common
from data_court import court
from vectorization import vectorizer
from train import default_train
from diagnostics import run_diagnostics
from custom_models.dense import dense_model
from custom_models.conv1d import conv1d_model
from custom_models.lstm import lstm_model
from custom_models.gru import gru_model


def create_baselines() -> None:
    tf.keras.utils.set_random_seed(common.seed)
    tf.config.experimental.enable_op_determinism()

    train_set, valid_set, test_set = court()

    text_vectorizer = vectorizer()

    models = {
        'dense': dense_model,
        'conv1d': conv1d_model,
        'lstm': lstm_model,
        'gru': gru_model
    }

    datasets = {
        'valid': valid_set,
        'test': test_set
    }

    results = []

    for model_name, build_model in models.items():
        tf.keras.utils.set_random_seed(common.seed)

        model = default_train(
            {
                'train_set': train_set,
                'valid_set': valid_set,
                'runs_name': model_name,
                'model': build_model(text_vectorizer),
                'lr': 1e-3
            }
        )

        for split_name, dataset in datasets.items():
            results.append(
                run_diagnostics(
                    {
                        'model': model,
                        'dataset': dataset,
                        'runs_name': model_name,
                        'split_name': split_name
                    }
                )
            )

    results_df = pd.DataFrame(results)
    results_df.to_csv(common.runs_path / 'results.csv', index=False)

    print(results_df.round(4).to_string(index=False))


if __name__ == '__main__':
    create_baselines()
