"""PEFT LoRA fine-tuning benchmark on DNABERT-2 (GTX 1650 4 GB VRAM optimized) + adapter persistence."""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import random
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from bioplatform.config import EXTERNAL_DNABERT2_REPO, LORA_ADAPTER_DIR, repo_relative
from bioplatform.evaluation import build_cds_utr_windows, disjoint_group_partition

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _safe_float(val: Any, default: float = 0.0, digits: int = 4) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if math.isnan(f) or math.isinf(f):
        return default
    return round(f, digits)


class DNAClassificationDataset(Dataset):
    """Simple PyTorch Dataset for DNA sequence classification."""

    def __init__(self, sequences: List[str], labels: List[int], tokenizer: Any, max_length: int) -> None:
        enc = tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_csv_split(path: Path) -> Tuple[List[str], List[int]]:
    """Load a DNABERT_2 sample_data CSV file (sequence,label)."""
    seqs: List[str] = []
    labels: List[int] = []
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) >= 2 and row[0].strip():
                seqs.append(row[0].strip().upper().replace("U", "T"))
                labels.append(int(row[1].strip()))
    return seqs, labels


def _inspect_external_dnabert2_sample() -> Dict[str, Any]:
    """Inspect the external DNABERT_2 checkout (see config.EXTERNAL_DNABERT2_REPO) and its sample_data split hygiene."""
    sample_dir = EXTERNAL_DNABERT2_REPO / "sample_data"
    finetune_script = EXTERNAL_DNABERT2_REPO / "finetune" / "train.py"
    info: Dict[str, Any] = {
        "repo_path": repo_relative(EXTERNAL_DNABERT2_REPO),
        "repo_found": EXTERNAL_DNABERT2_REPO.exists(),
        "finetune_script_found": finetune_script.exists(),
        "sample_data_found": sample_dir.exists(),
        "splits": {},
        "hygiene": {},
    }
    split_seqs: Dict[str, List[str]] = {}
    if sample_dir.exists():
        for split in ("train", "dev", "test"):
            p = sample_dir / f"{split}.csv"
            if p.exists():
                seqs, _ = _load_csv_split(p)
                info["splits"][split] = len(seqs)
                split_seqs[split] = seqs

    if "train" in split_seqs and "test" in split_seqs:
        train_set = set(split_seqs["train"])
        dev_set = set(split_seqs.get("dev", []))
        test_list = split_seqs["test"]
        overlap_rows = sum(1 for s in test_list if s in train_set)
        unseen_unique = list(dict.fromkeys(s for s in test_list if s not in train_set))
        info["hygiene"] = {
            "unique_train": len(train_set),
            "unique_dev": len(dev_set),
            "unique_test": len(set(test_list)),
            "train_test_overlap_rows": overlap_rows,
            "unseen_test_rows": len(unseen_unique),
        }
    return info


def _load_seq_cls_model(model_name: str, num_labels: int = 2) -> Tuple[Any, Any]:
    """Prefer local HuggingFace cache so LoRA fine-tuning runs reliably offline."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels, trust_remote_code=True, local_files_only=True
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels, trust_remote_code=True
        )
    return tokenizer, base_model


def _save_peft_adapter_unicode_safe(model: Any, save_dir: Path) -> None:
    """Save PEFT LoRA adapter_config.json & adapter_model.bin safely on Windows Unicode paths.

    PyTorch 1.13 C++ PyTorchFileWriter(str_path) fails on non-ASCII Windows paths (e.g. 'Masaüstü');
    streaming via an open Python binary handle bypasses ANSI fopen cleanly.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    active = getattr(model, "active_adapter", "default")
    peft_cfg = model.peft_config[active] if isinstance(model.peft_config, dict) else model.peft_config
    peft_cfg.save_pretrained(str(save_dir))
    state_dict = get_peft_model_state_dict(model)
    cpu_state = {k: v.detach().cpu() for k, v in state_dict.items()}
    with open(save_dir / "adapter_model.bin", "wb") as fh:
        torch.save(cpu_state, fh)


def _train_and_eval_lora(
    x_train: List[str],
    y_train: List[int],
    x_val: List[str],
    y_val: List[int],
    x_test: List[str],
    y_test: List[int],
    model_name: str,
    lora_cfg: Dict[str, Any],
    epochs: int,
    batch_size: int,
    save_dir: Optional[Path] = None,
    extra_eval_splits: Optional[Dict[str, Tuple[List[str], List[int]]]] = None,
    task_label: str = "cds_vs_utr",
    split_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train a PEFT LoRA adapter on GTX 1650 CUDA, evaluate splits, persist adapter + metrics, and free VRAM."""
    t0 = time.time()
    seed = int(lora_cfg.get("seed", 42))
    _set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = device == "cuda"
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tokenizer = None
    base_model = None
    model = None
    optimizer = None
    scaler = None

    try:
        tokenizer, base_model = _load_seq_cls_model(model_name, num_labels=2)
        target_modules = list(lora_cfg.get("target_modules", ["Wqkv", "dense"]))
        lora_r = int(lora_cfg.get("r", 8))
        lora_alpha = int(lora_cfg.get("alpha", 16))
        lora_dropout = float(lora_cfg.get("dropout", 0.05))
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="SEQ_CLS",
        )
        model = get_peft_model(base_model, peft_config).to(device)

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_pct = trainable_params / max(total_params, 1) * 100.0

        max_len = int(lora_cfg.get("max_length", 64))
        lr = float(lora_cfg.get("learning_rate", 5e-4))

        train_loader = DataLoader(
            DNAClassificationDataset(x_train, y_train, tokenizer, max_len),
            batch_size=batch_size,
            shuffle=True,
        )
        val_loader = DataLoader(
            DNAClassificationDataset(x_val, y_val, tokenizer, max_len),
            batch_size=batch_size,
            shuffle=False,
        )
        test_loader = DataLoader(
            DNAClassificationDataset(x_test, y_test, tokenizer, max_len),
            batch_size=batch_size,
            shuffle=False,
        )

        # Balanced class weights in CrossEntropy
        cnt_0 = max(sum(1 for y in y_train if y == 0), 1)
        cnt_1 = max(sum(1 for y in y_train if y == 1), 1)
        class_weights = torch.tensor(
            [len(y_train) / (2.0 * cnt_0), len(y_train) / (2.0 * cnt_1)],
            dtype=torch.float32,
            device=device,
        )
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

        def _eval_loader(loader: DataLoader) -> Dict[str, Any]:
            model.eval()
            all_preds: List[int] = []
            all_probs: List[float] = []
            all_labels: List[int] = []
            val_loss = 0.0
            n_batches = 0
            with torch.no_grad():
                for batch in loader:
                    ids = batch["input_ids"].to(device)
                    mask = batch["attention_mask"].to(device)
                    y = batch["labels"].to(device)
                    with torch.cuda.amp.autocast(enabled=use_fp16):
                        logits = model(input_ids=ids, attention_mask=mask).logits
                        loss = criterion(logits, y)
                    val_loss += float(loss.item())
                    n_batches += 1
                    probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                    preds = logits.float().argmax(dim=-1).cpu().numpy()
                    all_probs.extend(probs.tolist())
                    all_preds.extend(preds.tolist())
                    all_labels.extend(y.cpu().numpy().tolist())
            y_true = np.array(all_labels)
            y_pred = np.array(all_preds)
            y_prob = np.array(all_probs)
            auc = float(roc_auc_score(y_true, y_prob)) if len(set(all_labels)) == 2 else 0.0
            mcc = float(matthews_corrcoef(y_true, y_pred)) if len(set(all_labels)) == 2 else 0.0
            return {
                "n_samples": int(len(all_labels)),
                "loss": _safe_float(val_loss / max(n_batches, 1), 0.0, 4),
                "accuracy": _safe_float(accuracy_score(y_true, y_pred), 0.0, 4),
                "macro_f1": _safe_float(f1_score(y_true, y_pred, average="macro", zero_division=0), 0.0, 4),
                "mcc": _safe_float(mcc, 0.0, 4),
                "roc_auc": _safe_float(auc, 0.0, 4),
            }

        history: List[Dict[str, Any]] = []
        best_key = (-1.0, float("-inf"))
        best_state = None

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            n_b = 0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                y = batch["labels"].to(device)
                with torch.cuda.amp.autocast(enabled=use_fp16):
                    logits = model(input_ids=ids, attention_mask=mask).logits
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += float(loss.item())
                n_b += 1

            val_metrics = _eval_loader(val_loader)
            history.append({
                "epoch": ep,
                "train_loss": _safe_float(tr_loss / max(n_b, 1), 0.0, 4),
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_mcc": val_metrics["mcc"],
                "val_roc_auc": val_metrics["roc_auc"],
            })
            cur_key = (val_metrics["macro_f1"], -val_metrics["loss"])
            if cur_key >= best_key:
                best_key = cur_key
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        test_metrics = _eval_loader(test_loader)

        extra_metrics: Dict[str, Any] = {}
        if extra_eval_splits:
            for split_name, (xs, ys) in extra_eval_splits.items():
                if xs:
                    ldr = DataLoader(
                        DNAClassificationDataset(xs, ys, tokenizer, max_len),
                        batch_size=batch_size,
                        shuffle=False,
                    )
                    extra_metrics[split_name] = _eval_loader(ldr)

        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated()) / (1024 ** 2), 1)
            if device == "cuda"
            else 0.0
        )
        elapsed_sec = round(time.time() - t0, 2)

        adapter_dir_str: Optional[str] = None
        adapter_files: List[str] = []
        adapter_size_kb = 0.0
        if save_dir is not None and lora_cfg.get("save_adapter", True):
            _save_peft_adapter_unicode_safe(model, save_dir)
            meta_payload = {
                "task": task_label,
                "saved_at": dt.datetime.now().isoformat(timespec="seconds"),
                "model_name": model_name,
                "device": device,
                "peak_vram_mb": peak_vram_mb,
                "elapsed_sec": elapsed_sec,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "lora_dropout": lora_dropout,
                "target_modules": target_modules,
                "trainable_params": int(trainable_params),
                "total_params": int(total_params),
                "trainable_pct": round(trainable_pct, 3),
                "test_metrics": test_metrics,
                "extra_metrics": extra_metrics,
                "history": history,
            }
            if split_meta:
                meta_payload.update(split_meta)
            (save_dir / "metrics.json").write_text(
                json.dumps(meta_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            saved_paths = sorted(p for p in save_dir.iterdir() if p.is_file())
            adapter_files = [p.name for p in saved_paths]
            adapter_size_kb = round(sum(p.stat().st_size for p in saved_paths) / 1024.0, 1)
            adapter_dir_str = repo_relative(save_dir)

        return {
            "status": "ok",
            "device": device,
            "target_modules": target_modules,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "trainable_params": int(trainable_params),
            "total_params": int(total_params),
            "trainable_pct": round(trainable_pct, 3),
            "peak_vram_mb": peak_vram_mb,
            "history": history,
            "test_metrics": test_metrics,
            "extra_metrics": extra_metrics,
            "elapsed_sec": elapsed_sec,
            "adapter_dir": adapter_dir_str,
            "adapter_files": adapter_files,
            "adapter_size_kb": adapter_size_kb,
        }
    finally:
        del model, base_model, optimizer, scaler, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_external_dnabert2_sample_benchmark(
    model_name: str,
    lora_cfg: Dict[str, Any],
    adapter_root: Path,
) -> Dict[str, Any]:
    """Run a lightweight PEFT LoRA benchmark on the external DNABERT_2 checkout's sample_data."""
    sample_dir = EXTERNAL_DNABERT2_REPO / "sample_data"
    train_p = sample_dir / "train.csv"
    dev_p = sample_dir / "dev.csv"
    test_p = sample_dir / "test.csv"
    if not (train_p.exists() and dev_p.exists() and test_p.exists()):
        return {"status": "missing_sample_splits"}

    x_train, y_train = _load_csv_split(train_p)
    x_dev, y_dev = _load_csv_split(dev_p)
    x_test, y_test = _load_csv_split(test_p)
    if len(set(y_train)) < 2 or len(x_train) < 4:
        return {"status": "insufficient_sample_data"}

    # Deduplicated unseen subset of test.csv (rows whose sequence does not appear in train.csv)
    train_set = set(x_train)
    seen_unseen = set()
    x_unseen: List[str] = []
    y_unseen: List[int] = []
    for seq, lbl in zip(x_test, y_test):
        if seq not in train_set and seq not in seen_unseen:
            seen_unseen.add(seq)
            x_unseen.append(seq)
            y_unseen.append(lbl)

    extra_splits: Dict[str, Tuple[List[str], List[int]]] = {"dev": (x_dev, y_dev)}
    if x_unseen:
        extra_splits["unseen_test"] = (x_unseen, y_unseen)

    res = _train_and_eval_lora(
        x_train=x_train,
        y_train=y_train,
        x_val=x_dev,
        y_val=y_dev,
        x_test=x_test,
        y_test=y_test,
        model_name=model_name,
        lora_cfg=lora_cfg,
        epochs=int(lora_cfg.get("external_epochs", 4)),
        batch_size=int(lora_cfg.get("external_batch_size", 4)),
        save_dir=adapter_root / "external_sample_data",
        extra_eval_splits=extra_splits,
        task_label="external_dnabert2_sample_data",
    )
    return {
        "status": res["status"],
        "elapsed_sec": res["elapsed_sec"],
        "peak_vram_mb": res["peak_vram_mb"],
        "trainable_params": res["trainable_params"],
        "trainable_pct": res["trainable_pct"],
        "dev_metrics": res["extra_metrics"].get("dev"),
        "test_metrics": res["test_metrics"],
        "unseen_test_metrics": res["extra_metrics"].get("unseen_test"),
        "history": res["history"],
        "adapter_dir": res["adapter_dir"],
        "adapter_files": res["adapter_files"],
        "adapter_size_kb": res["adapter_size_kb"],
    }


def run_lora_cds_vs_utr_benchmark(
    genes: List[Dict[str, Any]],
    model_name: str,
    lora_cfg: Dict[str, Any],
    adapter_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fine-tune DNABERT-2 with PEFT LoRA on CDS vs UTR windows + external DNABERT_2 sample_data."""
    seed = int(lora_cfg.get("seed", 42))
    out_root = adapter_root or LORA_ADAPTER_DIR
    repo_info = _inspect_external_dnabert2_sample()

    seqs, labels, groups = build_cds_utr_windows(genes, window_bp=128, stride_bp=40)
    n_cds = sum(1 for y in labels if y == 1)
    n_utr = sum(1 for y in labels if y == 0)

    if n_cds < 10 or n_utr < 10:
        if repo_info["sample_data_found"] and lora_cfg.get("eval_external_sample", True):
            repo_info["benchmark"] = _run_external_dnabert2_sample_benchmark(model_name, lora_cfg, out_root)
        return {
            "status": "skipped_insufficient_data",
            "n_cds": n_cds,
            "n_utr": n_utr,
            "external_repo": repo_info,
        }

    # Gene-disjoint split: neighbouring windows overlap by 88 bp, so a random
    # split would put near-identical sequences in both train and test.
    partition = disjoint_group_partition(groups, labels, seed=seed)
    if partition is None:
        if repo_info["sample_data_found"] and lora_cfg.get("eval_external_sample", True):
            repo_info["benchmark"] = _run_external_dnabert2_sample_benchmark(model_name, lora_cfg, out_root)
        return {
            "status": "skipped_insufficient_groups",
            "n_cds": n_cds,
            "n_utr": n_utr,
            "n_genes": len(set(groups)),
            "split_strategy": "group_shuffle_by_gene",
            "external_repo": repo_info,
        }

    def _take(key: str) -> Tuple[List[str], List[int]]:
        idx = partition[key]
        return [seqs[i] for i in idx], [labels[i] for i in idx]

    x_train, y_train = _take("train")
    x_val, y_val = _take("val")
    x_test, y_test = _take("test")
    split_genes = {
        key: sorted({groups[i] for i in partition[key]}) for key in ("train", "val", "test")
    }

    main_res = _train_and_eval_lora(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        model_name=model_name,
        lora_cfg=lora_cfg,
        epochs=int(lora_cfg.get("epochs", 6)),
        batch_size=int(lora_cfg.get("batch_size", 8)),
        save_dir=out_root / "cds_vs_utr",
        task_label="cds_vs_utr",
        split_meta={
            "split_strategy": "group_shuffle_by_gene",
            "train_genes": split_genes["train"],
            "val_genes": split_genes["val"],
            "test_genes": split_genes["test"],
        },
    )

    if repo_info["sample_data_found"] and lora_cfg.get("eval_external_sample", True):
        repo_info["benchmark"] = _run_external_dnabert2_sample_benchmark(model_name, lora_cfg, out_root)

    return {
        "status": main_res["status"],
        "device": main_res["device"],
        "target_modules": main_res["target_modules"],
        "lora_r": main_res["lora_r"],
        "lora_alpha": main_res["lora_alpha"],
        "trainable_params": main_res["trainable_params"],
        "total_params": main_res["total_params"],
        "trainable_pct": main_res["trainable_pct"],
        "peak_vram_mb": main_res["peak_vram_mb"],
        "adapter_dir": main_res["adapter_dir"],
        "adapter_files": main_res["adapter_files"],
        "adapter_size_kb": main_res["adapter_size_kb"],
        "split_strategy": "group_shuffle_by_gene",
        "train_genes": split_genes["train"],
        "val_genes": split_genes["val"],
        "test_genes": split_genes["test"],
        "dataset": {
            "total": len(seqs),
            "n_cds": n_cds,
            "n_utr": n_utr,
            "n_genes": len(set(groups)),
            "train": len(x_train),
            "val": len(x_val),
            "test": len(x_test),
        },
        "history": main_res["history"],
        "test_metrics": main_res["test_metrics"],
        "elapsed_sec": main_res["elapsed_sec"],
        "external_repo": repo_info,
    }
