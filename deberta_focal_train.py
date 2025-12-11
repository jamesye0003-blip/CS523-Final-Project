
"""
Train a DeBERTa-v3-base multi-label toxic comment classifier with Focal Loss.

Assumptions:
  - Data directory: ./data
  - Raw data (optional): data/data.csv
  - Train/test splits (preferred): data/train.csv, data/test.csv
  - Columns:
      * comment_text: original text
      * toxic, severe_toxic, obscene, threat, insult, identity_hate: 0/1 labels

If train.csv / test.csv do not exist but data.csv does, the script will create a split.
Usage (basic):
    python deberta_focal_train.py

You can adjust hyperparameters in the CONSTANTS section below.
"""

import argparse
import logging
import os
import random
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

# Force use of slow tokenizer to avoid tiktoken conversion issues
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import (
    AutoModel,
    AutoTokenizer,
    DebertaV2Tokenizer,
    get_linear_schedule_with_warmup,
)

# =========================
# Constants & config
# =========================

DATA_DIR = Path("data")
RAW_DATA_PATH = DATA_DIR / "data.csv"
TRAIN_SPLIT_PATH = DATA_DIR / "train.csv"
TEST_SPLIT_PATH = DATA_DIR / "test.csv"

LABEL_COLS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

MODEL_NAME = "microsoft/deberta-v3-base"
RANDOM_STATE = 42

MAX_LEN = 256
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.1
EARLY_STOPPING_PATIENCE = 3  # Number of epochs to wait before early stopping

OUTPUT_DIR = Path("outputs/deberta_focal")
FIGURES_DIR = OUTPUT_DIR / "figures"
LOG_DIR = Path("log") / "deberta_focal_train"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# Utility functions
# =========================


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def clean_text(text: str) -> str:
    """Simple cleaning similar in spirit to the baseline notebook.

    - Lowercase
    - Remove URLs
    - Remove non-alphanumeric characters (keep basic punctuation)
    - Collapse multiple spaces
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # Keep letters / digits / basic punctuation
    text = re.sub(r"[^a-z0-9\s!?'.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def ensure_clean_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure df has a 'clean_comment_text' column."""
    if "clean_comment_text" in df.columns:
        return df
    if "comment_text" not in df.columns:
        raise ValueError(
            "DataFrame must contain 'comment_text' column to create 'clean_comment_text'."
        )
    df = df.copy()
    df["clean_comment_text"] = df["comment_text"].apply(clean_text)
    return df


def ensure_train_test_split() -> None:
    """Create train/test splits if they do not already exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if TRAIN_SPLIT_PATH.exists() and TEST_SPLIT_PATH.exists():
        logging.info(f"Found existing train/test splits in {DATA_DIR}.")
        return

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Expected raw data at {RAW_DATA_PATH}, but file does not exist."
        )

    logging.info(f"Creating train/test split from {RAW_DATA_PATH}...")
    df = pd.read_csv(RAW_DATA_PATH)
    df = ensure_clean_column(df)

    # Basic sanity check
    missing_labels = [c for c in LABEL_COLS if c not in df.columns]
    if missing_labels:
        raise ValueError(f"Missing label columns in raw data: {missing_labels}")

    # Concatenate labels into a string key for approximate stratification
    stratify_key = df[LABEL_COLS].astype(str).agg("".join, axis=1)
    # Check if stratification is possible: need at least 2 unique classes, each with at least 2 samples
    if stratify_key.nunique() < 2 or stratify_key.value_counts().min() < 2:
        stratify_key = None

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=stratify_key,
    )

    train_df.to_csv(TRAIN_SPLIT_PATH, index=False)
    test_df.to_csv(TEST_SPLIT_PATH, index=False)

    logging.info(
        f"Created train/test split: train {len(train_df)} rows, "
        f"test {len(test_df)} rows."
    )


# =========================
# Dataset & model
# =========================


class ToxicDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int):
        self.texts = list(texts)
        self.labels = labels.astype(np.float32).values
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item["labels"] = torch.from_numpy(self.labels[idx])
        return item


class FocalLoss(nn.Module):
    """Multi-label Focal Loss built on top of BCEWithLogits."""

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        # p_t = exp(-BCE)
        p_t = torch.exp(-bce_loss)
        loss = self.alpha * (1.0 - p_t) ** self.gamma * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class ToxicDebertaClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        # Use safetensors format to avoid torch.load vulnerability issue
        # This works with torch < 2.6
        self.encoder = AutoModel.from_pretrained(
            model_name,
            use_safetensors=True
        )
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Use CLS token representation
        pooled = outputs.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits


# =========================
# Early Stopping
# =========================


class EarlyStopping:
    """Early stopping to stop training when validation F1 doesn't improve."""
    
    def __init__(self, patience: int = 3, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, val_score: float) -> bool:
        """
        Check if training should stop.
        Returns True if should stop, False otherwise.
        """
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
        return self.early_stop


# =========================
# Training & evaluation
# =========================


def train_one_epoch(
    model,
    data_loader,
    optimizer,
    scheduler,
    criterion,
    epoch: int,
    logger=None,
) -> float:
    model.train()
    total_loss = 0.0

    for step, batch in enumerate(data_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()

        # Print progress every 50 steps (both console and log)
        if (step + 1) % 50 == 0:
            progress_msg = (
                f"Epoch {epoch} | Step {step + 1}/{len(data_loader)} | "
                f"Loss: {loss.item():.4f}"
            )
            print(progress_msg)
            if logger:
                logger.info(progress_msg)

    avg_loss = total_loss / max(len(data_loader), 1)
    return avg_loss


def evaluate(model, data_loader):
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_logits = np.concatenate(all_logits, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    probs = torch.sigmoid(torch.from_numpy(all_logits)).numpy()
    preds = (probs >= 0.5).astype(int)

    report = classification_report(
        all_labels,
        preds,
        target_names=LABEL_COLS,
        output_dict=True,
        zero_division=0,
    )
    return report, all_labels, preds


# =========================
# Main
# =========================


def main():
    parser = argparse.ArgumentParser(
        description="Train DeBERTa-v3-base with Focal Loss for multi-label toxic detection."
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS, help="Number of training epochs."
    )
    parser.add_argument(
        "--batch_size", type=int, default=BATCH_SIZE, help="Batch size."
    )
    parser.add_argument(
        "--max_len", type=int, default=MAX_LEN, help="Maximum sequence length."
    )
    parser.add_argument(
        "--lr", type=float, default=LEARNING_RATE, help="Learning rate."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=MODEL_NAME,
        help="Pretrained model name or path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(OUTPUT_DIR),
        help="Directory to save model and reports.",
    )
    parser.add_argument(
        "--skip_training",
        action="store_true",
        help="Skip training and load existing model for evaluation only.",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=EARLY_STOPPING_PATIENCE,
        help="Number of epochs to wait before early stopping.",
    )

    args = parser.parse_args()
    
    # Generate timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Print device information
    print(f"\n{'='*60}")
    print("Device Information")
    print(f"{'='*60}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
        print(f"GPU Count: {torch.cuda.device_count()}")
    print(f"Using Device: {device}")
    print(f"{'='*60}\n")

    set_seed(RANDOM_STATE)
    ensure_train_test_split()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create directories for figures and logs
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    log_file = LOG_DIR / f"training_log_{timestamp}.txt"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    # Log hyperparameters
    logger.info("="*60)
    logger.info("Training Configuration")
    logger.info("="*60)
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch Size: {args.batch_size}")
    logger.info(f"Max Length: {args.max_len}")
    logger.info(f"Learning Rate: {args.lr}")
    logger.info(f"Warmup Ratio: {WARMUP_RATIO}")
    logger.info(f"Early Stopping Patience: {args.early_stopping_patience}")
    logger.info(f"Random State: {RANDOM_STATE}")
    logger.info(f"Output Directory: {output_dir}")
    logger.info(f"Timestamp: {timestamp}")
    logger.info("="*60)
    
    # Print and log device information
    logger.info(f"\n{'='*60}")
    logger.info("Device Information")
    logger.info(f"{'='*60}")
    logger.info(f"PyTorch Version: {torch.__version__}")
    logger.info(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA Version: {torch.version.cuda}")
        logger.info(f"GPU Device: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Count: {torch.cuda.device_count()}")
    logger.info(f"Using Device: {device}")
    logger.info(f"{'='*60}\n")

    # Load data
    train_df = pd.read_csv(TRAIN_SPLIT_PATH)
    train_df = ensure_clean_column(train_df)

    test_df = pd.read_csv(TEST_SPLIT_PATH)
    test_df = ensure_clean_column(test_df)

    # Train/validation split from train.csv
    stratify_key = train_df[LABEL_COLS].astype(str).agg("".join, axis=1)
    # Check if stratification is possible: need at least 2 unique classes, each with at least 2 samples
    if stratify_key.nunique() < 2 or stratify_key.value_counts().min() < 2:
        stratify_key = None

    train_df_split, val_df = train_test_split(
        train_df,
        test_size=0.1,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=stratify_key,
    )

    logger.info(f"Training samples: {len(train_df_split)}")
    logger.info(f"Validation samples: {len(val_df)}")
    logger.info(f"Test samples: {len(test_df)}")

    # Prepare tokenizer and datasets
    # Force use of slow tokenizer to avoid tiktoken conversion issues
    logger.info(f"Loading tokenizer for {args.model_name}...")
    
    # Directly use DebertaV2Tokenizer to avoid AutoTokenizer's fast tokenizer conversion
    # DeBERTa-v3 uses DebertaV2Tokenizer under the hood
    try:
        tokenizer = DebertaV2Tokenizer.from_pretrained(
            args.model_name,
            use_fast=False
        )
        logger.info("Successfully loaded slow tokenizer using DebertaV2Tokenizer.")
    except Exception as e:
        logger.error(f"Failed to load DebertaV2Tokenizer: {e}")
        logger.error("\nTroubleshooting:")
        logger.error("1. Ensure sentencepiece is installed: pip install sentencepiece")
        logger.error("2. If already installed, try: pip install --upgrade sentencepiece transformers")
        logger.error("3. You may need to restart your Python environment after installing sentencepiece")
        raise

    y_train = train_df_split[LABEL_COLS]
    y_val = val_df[LABEL_COLS]
    y_test = test_df[LABEL_COLS]

    train_dataset = ToxicDataset(
        train_df_split["clean_comment_text"],
        y_train,
        tokenizer,
        max_len=args.max_len,
    )
    val_dataset = ToxicDataset(
        val_df["clean_comment_text"],
        y_val,
        tokenizer,
        max_len=args.max_len,
    )
    test_dataset = ToxicDataset(
        test_df["clean_comment_text"],
        y_test,
        tokenizer,
        max_len=args.max_len,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False
    )

    # Model, optimizer, scheduler, loss
    model = ToxicDebertaClassifier(args.model_name, num_labels=len(LABEL_COLS))
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(WARMUP_RATIO * total_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    criterion = FocalLoss(alpha=1.0, gamma=2.0, reduction="mean")

    # Check if model exists and skip training if requested
    model_save_path = output_dir / "model_state_dict.pt"
    if args.skip_training and model_save_path.exists():
        logger.info(f"Loading existing model from {model_save_path}...")
        model.load_state_dict(torch.load(model_save_path, map_location=device))
        logger.info("Model loaded successfully. Skipping training.")
        train_losses = []
        val_f1_scores = []
    else:
        # Training loop with early stopping
        best_val_macro_f1 = -1.0
        best_state_dict = None
        train_losses = []
        val_f1_scores = []
        early_stopping = EarlyStopping(patience=args.early_stopping_patience)

        print("\n" + "="*60)
        print("Starting training...")
        print("="*60 + "\n")
        logger.info("Starting training...")
        
        for epoch in range(1, args.epochs + 1):
            # Print epoch header to console
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{args.epochs}")
            print(f"{'='*60}")
            logger.info(f"\n{'='*60}")
            logger.info(f"Epoch {epoch}/{args.epochs}")
            logger.info(f"{'='*60}")
            
            # Train one epoch
            avg_train_loss = train_one_epoch(
                model, train_loader, optimizer, scheduler, criterion, epoch, logger
            )
            train_losses.append(avg_train_loss)
            
            # Print and log average training loss
            train_loss_msg = f"Average training loss: {avg_train_loss:.4f}"
            print(train_loss_msg)
            logger.info(train_loss_msg)

            # Evaluate on validation set
            print("Evaluating on validation set...")
            logger.info("Evaluating on validation set...")
            val_report, _, _ = evaluate(model, val_loader)
            val_macro_f1 = val_report.get("macro avg", {}).get("f1-score", 0.0)
            val_f1_scores.append(val_macro_f1)
            
            # Print and log validation F1
            val_f1_msg = f"Validation macro F1: {val_macro_f1:.4f}"
            print(val_f1_msg)
            logger.info(val_f1_msg)

            # Save best model in memory
            if val_macro_f1 > best_val_macro_f1:
                best_val_macro_f1 = val_macro_f1
                best_state_dict = model.state_dict().copy()
                best_msg = f"✓ New best validation F1: {best_val_macro_f1:.4f}"
                print(best_msg)
                logger.info(best_msg)

            # Save per-epoch validation report
            val_report_df = pd.DataFrame(val_report).T
            val_report_df.to_csv(
                output_dir / f"val_classification_report_epoch{epoch}.csv"
            )

            # Check early stopping
            if early_stopping(val_macro_f1):
                early_stop_msg = f"\nEarly stopping triggered at epoch {epoch}"
                best_f1_msg = f"Best validation F1: {best_val_macro_f1:.4f}"
                print(early_stop_msg)
                print(best_f1_msg)
                logger.info(early_stop_msg)
                logger.info(best_f1_msg)
                break

        # Restore best model
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
            restore_msg = f"Loaded best model state (macro F1 = {best_val_macro_f1:.4f})."
            print(restore_msg)
            logger.info(restore_msg)

        # Save model & tokenizer after training
        print("\nSaving model and tokenizer...")
        logger.info("Saving model and tokenizer...")
        model_save_path = output_dir / "model_state_dict.pt"
        torch.save(model.state_dict(), model_save_path)
        tokenizer.save_pretrained(output_dir)
        save_model_msg = f"Saved model state dict to {model_save_path}"
        save_tokenizer_msg = f"Saved tokenizer to {output_dir}"
        print(save_model_msg)
        print(save_tokenizer_msg)
        logger.info(save_model_msg)
        logger.info(save_tokenizer_msg)
        
        # Plot training curves
        if len(train_losses) > 0:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # Plot training loss
            epochs_range = range(1, len(train_losses) + 1)
            ax1.plot(epochs_range, train_losses, 'b-', label='Training Loss', linewidth=2)
            ax1.set_xlabel('Epoch', fontsize=12)
            ax1.set_ylabel('Loss', fontsize=12)
            ax1.set_title('Training Loss Over Epochs', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=11)
            
            # Plot validation F1
            ax2.plot(epochs_range, val_f1_scores, 'r-', label='Validation Macro F1', linewidth=2, marker='o')
            ax2.set_xlabel('Epoch', fontsize=12)
            ax2.set_ylabel('Macro F1 Score', fontsize=12)
            ax2.set_title('Validation Macro F1 Over Epochs', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=11)
            
            plt.tight_layout()
            training_curves_path = FIGURES_DIR / f"training_curves_{timestamp}.png"
            plt.savefig(training_curves_path, dpi=150, bbox_inches="tight")
            curves_msg = f"Saved training curves to {training_curves_path}"
            print(curves_msg)
            logger.info(curves_msg)
            plt.close()
            
            # Save training history to CSV
            history_df = pd.DataFrame({
                'epoch': epochs_range,
                'train_loss': train_losses,
                'val_macro_f1': val_f1_scores
            })
            history_path = output_dir / f"training_history_{timestamp}.csv"
            history_df.to_csv(history_path, index=False)
            history_msg = f"Saved training history to {history_path}"
            print(history_msg)
            logger.info(history_msg)

    # Final evaluation on test set
    print("\n" + "="*60)
    print("Evaluating on test set...")
    print("="*60)
    logger.info("="*60)
    logger.info("Evaluating on test set...")
    logger.info("="*60)
    
    test_report, y_true, y_pred = evaluate(model, test_loader)
    test_report_df = pd.DataFrame(test_report).T
    test_report_df.to_csv(output_dir / f"test_classification_report_{timestamp}.csv")
    print("Test evaluation completed.")
    logger.info("Test evaluation completed.")
    
    # Format test output similar to baseline.ipynb
    test_label_metrics = test_report_df.loc[LABEL_COLS, ["precision", "recall", "f1-score"]]
    test_macro_metrics = test_report_df.loc[["macro avg", "weighted avg"], ["precision", "recall", "f1-score"]]
    test_summary_table = test_report_df.loc[LABEL_COLS + ["macro avg", "weighted avg"], ["precision", "recall", "f1-score", "support"]]
    test_summary_table = test_summary_table.round({"precision": 3, "recall": 3, "f1-score": 3})
    
    logger.info("\nTest macro / weighted averages:")
    logger.info(f"\n{test_macro_metrics}")
    logger.info("\nTest metrics table (copyable):")
    logger.info(f"\n{test_summary_table.to_string()}")
    
    # Also print to console
    print("\nTest macro / weighted averages:")
    print(test_macro_metrics)
    print("\nTest metrics table (copyable):")
    print(test_summary_table.to_string())
    
    # Generate confusion matrices
    print("\nGenerating confusion matrices...")
    logger.info("Generating confusion matrices...")
    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    axes = axes.flatten()
    
    for idx, label in enumerate(LABEL_COLS):
        ax = axes[idx]
        cm = confusion_matrix(y_true[:, idx], y_pred[:, idx])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            square=True,
            ax=ax
        )
        ax.set_title(f"Confusion Matrix: {label}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True", fontsize=10)
    
    plt.tight_layout()
    confusion_matrix_path = FIGURES_DIR / f"multilabel_confusion_matrices_{timestamp}.png"
    plt.savefig(confusion_matrix_path, dpi=150, bbox_inches="tight")
    cm_msg = f"Saved confusion matrices to {confusion_matrix_path}"
    print(cm_msg)
    logger.info(cm_msg)
    plt.close()
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print(f"Log file: {log_file}")
    print(f"Figures directory: {FIGURES_DIR}")
    print("="*60)
    logger.info("="*60)
    logger.info("Training completed successfully!")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Figures directory: {FIGURES_DIR}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
