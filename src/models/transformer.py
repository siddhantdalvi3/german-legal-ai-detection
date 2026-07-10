import logging
from pathlib import Path

import mlflow
import numpy as np
from datasets import Dataset, load_from_disk
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertConfig,
    BertForSequenceClassification,
    BertTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.config import (
    AVAILABLE_TRANSFORMER_MODELS,
    BERT_MAX_LENGTH,
    CHECKPOINT_DIR,
    LOGS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    get_device,
    supports_fp16,
)
from src.utils.metrics import threshold_metrics

logger = logging.getLogger(__name__)

HF_NAME_TO_KEY = {v: k for k, v in AVAILABLE_TRANSFORMER_MODELS.items()}

OUTPUT_DIR = str(CHECKPOINT_DIR / "gbert_lora")


def _model_save_dir(model_name: str) -> str:
    key = HF_NAME_TO_KEY.get(model_name, model_name.split("/")[-1])
    return str(MODELS_DIR / f"{key}_lora")


def _get_device() -> str:
    if not hasattr(_get_device, "_cached"):
        _get_device._cached = get_device()
        logger.info(f"Transformer using device: {_get_device._cached}")
    return _get_device._cached


def tokenize_function(examples, tokenizer) -> dict:
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=BERT_MAX_LENGTH,
    )


def prepare_dataset(
    texts, labels, model_name: str, cache_dir: str | None = None
) -> tuple:
    if cache_dir is not None and Path(cache_dir).exists():
        logger.info(f"Loading cached dataset from {cache_dir}")
        tokenizer = AutoTokenizer.from_pretrained(str(Path(cache_dir)))
        return load_from_disk(cache_dir), tokenizer

    data = Dataset.from_dict({"text": texts, "label": labels})
    logger.info(f"Loading tokenizer model: {model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except ValueError:
        try:
            logger.warning("Fast tokenizer unavailable, falling back to slow tokenizer")
            tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        except ValueError:
            logger.info("Using BertTokenizer")
            tokenizer = BertTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    data = data.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"],
    )
    data.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    if cache_dir is not None:
        logger.info(f"Caching tokenized dataset to {cache_dir}")
        data.save_to_disk(cache_dir)
        tokenizer.save_pretrained(cache_dir)
    return data, tokenizer


def _find_latest_checkpoint() -> str | None:
    checkpoint_dir = Path(OUTPUT_DIR)
    if not checkpoint_dir.exists():
        return None
    checkpoints = sorted(checkpoint_dir.glob("checkpoint-*"))
    if not checkpoints:
        return None
    latest = checkpoints[-1]
    logger.info(f"Found checkpoint: {latest}")
    return str(latest)


def create_lora_model(model_name: str, num_labels: int = 2):
    try:
        config = AutoConfig.from_pretrained(model_name, num_labels=num_labels)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, config=config
        )
    except ValueError:
        logger.info("Using Bert Config and Sequence Classification")
        config = BertConfig.from_pretrained(model_name, num_labels=num_labels)
        model = BertForSequenceClassification.from_pretrained(model_name, config=config)

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    if np.any(np.isnan(logits)):
        logger.warning(
            f"NaN detected in logits ({np.isnan(logits).sum()}/{logits.size} values). Replacing with 0."
        )
        logits = np.nan_to_num(logits, nan=0.0)
    probabilities = 1 / (1 + np.exp(-logits))
    y_prob = probabilities[:, 1] if probabilities.ndim > 1 else probabilities
    return threshold_metrics(y_prob, labels)


def train_transformer(
    texts_train,
    labels_train,
    texts_val,
    labels_val,
    model_name: str = "deepset/gbert-base",
    experiment_name: str = "transformer_lora",
    resume: bool = False,
    subsample: int | None = None,
):
    mlflow.set_experiment(experiment_name)

    if subsample and len(texts_train) > subsample:
        logger.info(f"Subsampling train set from {len(texts_train)} to {subsample}")
        import random

        combined = list(zip(texts_train, labels_train))
        random.seed(RANDOM_SEED)
        sampled = random.sample(combined, subsample)
        texts_train, labels_train = zip(*sampled) if sampled else ([], [])
    if subsample and len(texts_val) > subsample:
        logger.info(f"Subsampling val set from {len(texts_val)} to {subsample}")
        combined = list(zip(texts_val, labels_val))
        random.seed(RANDOM_SEED)
        sampled = random.sample(combined, subsample)
        texts_val, labels_val = zip(*sampled) if sampled else ([], [])

    dataset_cache = Path(OUTPUT_DIR) / "tokenized_dataset"
    cache_suffix = f"_{subsample}" if subsample else "_full"
    train_cache = dataset_cache / f"train{cache_suffix}"
    val_cache = dataset_cache / f"val{cache_suffix}"

    short_name = model_name.split("/")[-1]
    logger.info(
        f"Preparing {short_name} datasets: {len(texts_train)} train, {len(texts_val)} val"
    )
    logger.info(f"Loading tokenizer: {model_name}")
    train_dataset, tokenizer = prepare_dataset(
        texts_train,
        labels_train,
        model_name,
        cache_dir=str(train_cache) if not resume else None,
    )
    val_dataset, _ = prepare_dataset(
        texts_val,
        labels_val,
        model_name,
        cache_dir=str(val_cache) if not resume else None,
    )
    logger.info(
        f"Train dataset size: {len(train_dataset)}, Val dataset size: {len(val_dataset)}"
    )

    last_checkpoint = _find_latest_checkpoint() if resume else None
    if last_checkpoint:
        logger.info("Loading LoRA model from checkpoint (resuming)...")
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            AutoModelForSequenceClassification.from_pretrained(model_name),
            last_checkpoint,
        )
    else:
        logger.info(f"Creating fresh LoRA model ({short_name})...")
        model = create_lora_model(model_name)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="steps",
        eval_steps=min(2000, max(1, len(texts_train) // 4)),
        save_strategy="steps",
        save_steps=2000,
        save_total_limit=3,
        learning_rate=2e-5,
        per_device_train_batch_size=128,
        per_device_eval_batch_size=256,
        gradient_accumulation_steps=1,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_dir=str(LOGS_DIR),
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="precision_at_0.9",
        greater_is_better=True,
        fp16=supports_fp16(),
        dataloader_num_workers=8,
        report_to="mlflow",
        seed=RANDOM_SEED,
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "model": model_name,
                "max_length": BERT_MAX_LENGTH,
                "lora_r": 8,
                "lora_alpha": 16,
                "lora_dropout": 0.1,
                "learning_rate": 2e-5,
                "epochs": 3,
                "batch_size": 128,
                "grad_accum": 1,
                "resumed_from": last_checkpoint or "fresh",
                "train_samples": len(texts_train),
            }
        )

        logger.info(
            f"Starting {short_name} training (3 epochs, early stopping patience=2)..."
            f"{' [resuming from checkpoint]' if last_checkpoint else ''}"
        )
        trainer.train(resume_from_checkpoint=last_checkpoint)

        eval_metrics = trainer.evaluate()
        mlflow.log_metrics({f"val_{k}": v for k, v in eval_metrics.items()})

        logger.info(f"{short_name} training complete, saving model...")
        model_path = _model_save_dir(model_name)
        if Path(model_path).exists():
            import shutil
            shutil.rmtree(model_path)
        trainer.save_model(model_path)
        tokenizer.save_pretrained(model_path)
        mlflow.log_artifacts(model_path, artifact_path=f"{short_name}_lora_model")

        logger.info(f"{short_name} model saved. Run ID: {run.info.run_id}")
        return model, tokenizer, run.info.run_id


def train_gbert(
    texts_train,
    labels_train,
    texts_val,
    labels_val,
    resume: bool = False,
    subsample: int | None = None,
):
    return train_transformer(
        texts_train,
        labels_train,
        texts_val,
        labels_val,
        model_name="deepset/gbert-base",
        experiment_name="gbert_lora",
        resume=resume,
        subsample=subsample,
    )
