import tensorflow as tf
import pandas as pd
import common


def default_train(train_dict):
    model = train_dict['model']

    run_path = common.runs_path / train_dict['runs_name']
    run_path.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=common.patience,
            mode='min',
            monitor='val_loss',
            restore_best_weights=True
        ),

        tf.keras.callbacks.ModelCheckpoint(
            filepath=run_path / 'best.keras',
            monitor='val_loss',
            mode='min',
            save_best_only=True
        )
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=train_dict['lr']),
        loss={
            'spam': tf.keras.losses.BinaryCrossentropy()
        },
        metrics={
            'spam': [
                tf.keras.metrics.Precision(name='precision', thresholds=common.threshold),
                tf.keras.metrics.Recall(name='recall', thresholds=common.threshold)
            ]
        }
    )

    history = model.fit(
        train_dict['train_set'],
        validation_data=train_dict['valid_set'],
        callbacks=callbacks,
        epochs=common.epochs,
        shuffle=False,
        verbose=2
    )

    history_df = pd.DataFrame(history.history)
    history_df.index = history_df.index + 1
    history_df.index.name = 'epoch'
    history_df.to_csv(run_path / 'history.csv')

    return model
