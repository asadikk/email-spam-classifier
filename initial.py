import tensorflow as tf
import numpy as np
from data_court import court
from transformers import AutoTokenizer, TFAutoModel
from helpers.nlp.backbones import BERT, DSBERT, ROBERTA, DEBERTA # type: ignore

data = np.load('numpy_arrays.npz', allow_pickle=True)

X_train = data['X_train']
X_valid = data['X_valid']
y_train = data['y_train']
y_valid = data['y_valid']


# Learn pytorch for pre-trained models and as a new adopted framework