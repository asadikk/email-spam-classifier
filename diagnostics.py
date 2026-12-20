import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)
import common


def run_diagnostics(diag_dict):
    dataset = diag_dict['dataset']

    true_labels = np.concatenate(
        [y['spam'].numpy() for _, y in dataset]
    )

    probabilities = diag_dict['model'].predict(
        dataset,
        verbose=0
    )['spam'].flatten()

    predicted_labels = (probabilities >= common.threshold).astype(np.int32)

    display = ConfusionMatrixDisplay.from_predictions(
        true_labels,
        predicted_labels,
        display_labels=['Not Spam', 'Spam'],
        cmap='magma'
    )

    display.ax_.set_title(f"{diag_dict['runs_name']} ({diag_dict['split_name']})")

    display.figure_.savefig(
        common.runs_path / diag_dict['runs_name'] / f"{diag_dict['split_name']}_conf_mx.png",
        dpi=300,
        bbox_inches='tight'
    )

    plt.close(display.figure_)

    return {
        'model': diag_dict['runs_name'],
        'split': diag_dict['split_name'],
        'accuracy': accuracy_score(true_labels, predicted_labels),
        'precision': precision_score(true_labels, predicted_labels),
        'recall': recall_score(true_labels, predicted_labels),
        'f1': f1_score(true_labels, predicted_labels)
    }
