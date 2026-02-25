# ========================================================================
# FILE: train_cnn_model_60.py
# PURPOSE: Train CNN model on gravity_dataset_100k.npz with 60 obs points
# OUTPUT:
#   - trained_cnn_model_60.h5
#   - model_scalers_60.pkl
#   - training_info_60.json
#   - training_history_60.png
#   - test_results_60.png
# ========================================================================

import numpy as np
import matplotlib.pyplot as plt
import os
import time
from datetime import datetime
import json
import pickle

# TensorFlow / Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    print(f"✓ TensorFlow version: {tf.__version__}")
except ImportError:
    print("ERROR: TensorFlow not installed!")
    print("Install with: pip install tensorflow")
    raise SystemExit

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ------------------------------------------------------------------------
# CNN architecture (for 60 observation points)
# ------------------------------------------------------------------------
def build_cnn_model(input_length=60):
    """
    Build CNN architecture for Fourier coefficient prediction.
    """
    model = models.Sequential([
        layers.Input(shape=(input_length, 1)),

        # Block 1
        layers.Conv1D(filters=64, kernel_size=5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.2),

        # Block 2
        layers.Conv1D(filters=128, kernel_size=5, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.2),

        # Block 3
        layers.Conv1D(filters=256, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),

        # Block 4
        layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),

        # Dense layers
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),

        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),

        # Output (regression)
        layers.Dense(1, activation='linear')
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mean_squared_error',
        metrics=['mae', 'mse']
    )
    return model


# ------------------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------------------
def load_dataset(dataset_file='gravity_dataset_100k.npz'):
    print("=" * 80)
    print("LOADING DATASET")
    print("=" * 80)

    if not os.path.exists(dataset_file):
        print(f"ERROR: Dataset file '{dataset_file}' not found!")
        print("Make sure you ran generate_training_dataset.py with 60 obs points.")
        return None, None

    data = np.load(dataset_file)
    X = data['X']
    y = data['y']

    print(f"✓ Dataset loaded from: {dataset_file}")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  n_obs (from file): {data['n_obs']}")
    print(f"  n_samples (from file): {data['n_samples']}")
    print(f"  timestamp: {data['timestamp']}")

    if X.shape[1] != 60:
        print(f"WARNING: X has {X.shape[1]} observation points, expected 60.")

    return X, y


# ------------------------------------------------------------------------
# Prepare data: split + scale
# ------------------------------------------------------------------------
def prepare_data(X, y, test_size=0.15, val_size=0.15, random_state=42):
    print("\n" + "=" * 80)
    print("PREPARING DATA")
    print("=" * 80)

    # Split train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Split train vs val
    val_size_adj = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adj, random_state=random_state
    )

    print(f"Data split:")
    print(f"  Training:   {len(X_train):6,} samples ({100 * len(X_train) / len(X):5.1f}%)")
    print(f"  Validation: {len(X_val):6,} samples ({100 * len(X_val) / len(X):5.1f}%)")
    print(f"  Testing:    {len(X_test):6,} samples ({100 * len(X_test) / len(X):5.1f}%)")

    # Scale X
    print("\nScaling features (X)...")
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    # Reshape for Conv1D (add channel dimension)
    X_train_scaled = X_train_scaled.reshape(-1, X_train.shape[1], 1)
    X_val_scaled = X_val_scaled.reshape(-1, X_val.shape[1], 1)
    X_test_scaled = X_test_scaled.reshape(-1, X_test.shape[1], 1)

    # Scale y
    print("Scaling targets (y)...")
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    print("✓ Data preparation complete")

    return (X_train_scaled, y_train_scaled,
            X_val_scaled, y_val_scaled,
            X_test_scaled, y_test_scaled,
            scaler_X, scaler_y)


# ------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------
def train_model(model, X_train, y_train, X_val, y_val,
                epochs=200, batch_size=32):
    print("\n" + "=" * 80)
    print("TRAINING MODEL")
    print("=" * 80)
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Training samples: {len(X_train):,}")

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=25,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            'best_cnn_model_60.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]

    start = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    elapsed = time.time() - start

    print("-" * 80)
    print(f"✓ Training complete in {elapsed / 60:.2f} minutes")
    print(f"  Final train loss: {history.history['loss'][-1]:.4f}")
    print(f"  Final val loss:   {history.history['val_loss'][-1]:.4f}")
    print(f"  Best val loss:    {min(history.history['val_loss']):.4f}")
    print(f"  Epochs trained:   {len(history.history['loss'])}")

    return history


# ------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test_scaled, scaler_y):
    print("\n" + "=" * 80)
    print("EVALUATING MODEL ON TEST SET")
    print("=" * 80)

    # Predict
    y_pred_scaled = model.predict(X_test, verbose=0)

    # Inverse scale
    y_pred = scaler_y.inverse_transform(y_pred_scaled).flatten()
    y_true = scaler_y.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()

    # Round to integer coefficients
    y_pred_int = np.clip(np.round(y_pred), 1, 50).astype(int)

    mae = np.mean(np.abs(y_true - y_pred_int))
    mse = np.mean((y_true - y_pred_int) ** 2)
    rmse = np.sqrt(mse)
    acc_perfect = np.mean(y_true == y_pred_int) * 100
    acc_1 = np.mean(np.abs(y_true - y_pred_int) <= 1) * 100
    acc_2 = np.mean(np.abs(y_true - y_pred_int) <= 2) * 100

    print("\nTest set performance:")
    print(f"  MAE:              {mae:.4f} coeffs")
    print(f"  RMSE:             {rmse:.4f} coeffs")
    print(f"  Perfect accuracy: {acc_perfect:.2f}%")
    print(f"  Accuracy (±1):    {acc_1:.2f}%")
    print(f"  Accuracy (±2):    {acc_2:.2f}%")

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "Accuracy_Perfect": acc_perfect,
        "Accuracy_±1": acc_1,
        "Accuracy_±2": acc_2
    }

    return metrics, y_true, y_pred_int


# ------------------------------------------------------------------------
# Plot functions
# ------------------------------------------------------------------------
def plot_training_history(history, out_file='training_history_60.png'):
    print("\nSaving training history plot...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history['mae'], label='Train MAE', linewidth=2)
    axes[1].plot(history.history['val_mae'], label='Val MAE', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].set_title('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {out_file}")
    plt.close(fig)


def plot_test_results(y_true, y_pred, out_file='test_results_60.png'):
    print("Saving test results plot...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Predicted vs true
    axes[0].scatter(y_true, y_pred, alpha=0.3, s=10)
    axes[0].plot([y_true.min(), y_true.max()],
                 [y_true.min(), y_true.max()],
                 'r--', linewidth=2)
    axes[0].set_xlabel('True Coefficients')
    axes[0].set_ylabel('Predicted Coefficients')
    axes[0].set_title('Predicted vs True')
    axes[0].grid(True, alpha=0.3)

    # Error histogram
    errors = y_pred - y_true
    axes[1].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[1].axvline(0, color='r', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Prediction Error')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Error Distribution')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {out_file}")
    plt.close(fig)


# ------------------------------------------------------------------------
# Save model + scalers + info
# ------------------------------------------------------------------------
def save_artifacts(model, scaler_X, scaler_y, metrics, history):
    print("\n" + "=" * 80)
    print("SAVING MODEL AND ARTIFACTS")
    print("=" * 80)

    model.save('trained_cnn_model_60.h5')
    print("✓ Model saved: trained_cnn_model_60.h5")

    with open('model_scalers_60.pkl', 'wb') as f:
        pickle.dump({'scaler_X': scaler_X, 'scaler_y': scaler_y}, f)
    print("✓ Scalers saved: model_scalers_60.pkl")

    info = {
        "metrics": metrics,
        "training_date": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "epochs_trained": len(history.history['loss']),
        "best_val_loss": float(min(history.history['val_loss'])),
        "final_val_loss": float(history.history['val_loss'][-1]),
        "input_length": 60
    }
    with open('training_info_60.json', 'w') as f:
        json.dump(info, f, indent=4)
    print("✓ Training info saved: training_info_60.json")


# ------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------
def main():
    print("\n" + "=" * 80)
    print("CNN TRAINING (60 OBS POINTS)")
    print("=" * 80)

    X, y = load_dataset('gravity_dataset_100k.npz')
    if X is None:
        return

    (X_train, y_train,
     X_val, y_val,
     X_test, y_test,
     scaler_X, scaler_y) = prepare_data(X, y)

    print("\n" + "=" * 80)
    print("BUILDING MODEL")
    print("=" * 80)
    model = build_cnn_model(input_length=60)
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")

    history = train_model(model, X_train, y_train, X_val, y_val,
                          epochs=200, batch_size=32)

    metrics, y_true, y_pred = evaluate_model(model, X_test, y_test, scaler_y)

    plot_training_history(history, out_file='training_history_60.png')
    plot_test_results(y_true, y_pred, out_file='test_results_60.png')

    save_artifacts(model, scaler_X, scaler_y, metrics, history)

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE (60 OBS POINTS)")
    print("=" * 80)
    print("\nGenerated files:")
    print("  trained_cnn_model_60.h5")
    print("  model_scalers_60.pkl")
    print("  training_info_60.json")
    print("  training_history_60.png")
    print("  test_results_60.png")
    print("=" * 80)


if __name__ == '__main__':
    main()
