"""Checked data and job reuse for run_v7_abc.sh. No GPU initialization on cache hits."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_result(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def validate_shards(folder: Path, dataset: str) -> None:
    """Reject mixed shards, incorrect sizes, and failed document-level splits."""
    meta = read_result(folder / "meta.json")
    wiki = dataset == "wikitext103_val"
    allowed = ("wikitext103", "wikitext103_val") if wiki else (dataset,)
    if meta.get("dataset") not in allowed or not meta.get("tokenizer") or not meta.get("vocab_size"):
        raise ValueError(f"{folder}: expected {dataset} metadata")
    if not wiki and not isinstance(meta.get("byte_level"), bool):
        raise ValueError(f"{folder}: missing byte_level metadata")
    itemsize = {"uint16": 2, "uint32": 4}.get(meta.get("dtype", "uint16"))
    for split in (("val",) if wiki else ("train", "val")):
        path = folder / f"{split}.bin"
        if not itemsize or not path.is_file() or not path.stat().st_size or (
            path.stat().st_size != itemsize * meta.get(f"{split}_tokens", 0)
        ):
            raise ValueError(f"Incomplete shard: {path}")
        if wiki and meta.get("val_sha256") and file_digest(path) != meta["val_sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
    if not wiki:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from data.pretrain_data import verify_disjoint_shards
        audit = verify_disjoint_shards(folder)
        if not audit["train_docs_checked"] or not audit["val_docs_checked"] or audit["exact_doc_overlap"]:
            raise ValueError(f"Failed document disjointness check: {audit}")
        for key in ("train_sha256", "val_sha256"):
            if meta.get(key) and audit[key] != meta[key]:
                raise ValueError(f"{folder}: {key} mismatch")
        print(f"[Disjoint] {audit}", file=sys.stderr)


def ensure_shards(folder: Path, dataset: str, tokens: int) -> Path:
    """Publish only a validated directory. Never delete or overwrite a partial user cache."""
    if folder.exists():
        try:
            validate_shards(folder, dataset)
            return folder
        except ValueError as exc:
            print(f"[Preserve] {exc}", file=sys.stderr)
        folder = folder.with_name(f"{folder.name}.v7-{dataset}-{tokens}")
        if folder.exists():
            validate_shards(folder, dataset)
            return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=f".{folder.name}-") as tmp:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/prepare_data.py"), "--dataset", dataset,
             "--max-tokens", str(tokens), "--out-dir", tmp], check=True, stdout=sys.stderr,
        )
        validate_shards(Path(tmp), dataset)
        Path(tmp).rename(folder)
    return folder


def job_id(command: list[str]) -> str:
    """Bind cached outputs to arguments, model code, actual data and evaluated weights."""
    files = sorted((ROOT / "holonomy_lm").glob("*.py"))
    files += [Path(__file__), ROOT / "data/pretrain_data.py"]
    files.extend(Path(arg) for arg in command if arg.endswith(".py"))
    if "--data-dir" in command:
        folder = Path(command[command.index("--data-dir") + 1])
        files += [folder / "meta.json", folder / "val.bin"]
        if "--out-dir" in command:
            files.append(folder / "train.bin")
    if "--ckpt" in command:
        files.append(Path(command[command.index("--ckpt") + 1]))
    backend = [os.getenv(key, "0") for key in ("HOLONOMY_NO_TRITON", "HOLONOMY_DISABLE_TRITON")]
    data = [command, backend, [file_digest(path) for path in files]]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def training_status(folder: Path, run_id: str, steps: int) -> str:
    summary = read_result(folder / "base_results.json")
    ckpt = folder / "base_latest.pt"
    if (summary.get("run_id") != run_id or summary.get("target_steps") != steps
            or not ckpt.is_file() or not ckpt.stat().st_size
            or summary.get("checkpoint_sha256") != file_digest(ckpt)):
        return "start"
    step = summary.get("steps")
    if step == steps and summary.get("completed") is True:
        return "done"
    if isinstance(step, int) and 0 < step < steps and summary.get("completed") is False:
        return "resume"
    return "start"


def run_job(command: list[str]) -> None:
    run_id = job_id(command)
    if "--out-dir" in command:
        folder = Path(command[command.index("--out-dir") + 1])
        steps = int(command[command.index("--steps") + 1])
        status = training_status(folder, run_id, steps)
        print(f"[{status}] {folder}", flush=True)
        if status == "done":
            return
        args = [*command, "--run-id", run_id]
        if status == "resume":
            args += ["--resume", str(folder / "base_latest.pt")]
        subprocess.run(args, check=True)
        if training_status(folder, run_id, steps) != "done":
            raise RuntimeError(f"{folder}: no verified final checkpoint at step {steps}")
        return

    path = Path(command[command.index("--out") + 1])
    previous = read_result(path)
    if previous.get("run_id") == run_id and (previous.get("tasks") or previous.get("ood_ppls")):
        print(f"[skip] {path}")
        return
    # Run into a private file. A failed job never gets a matching completion ID.
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / path.name
        args = list(command)
        args[args.index("--out") + 1] = str(partial)
        subprocess.run(args, check=True)
        result = read_result(partial)
        if not (result.get("tasks") or result.get("ood_ppls")):
            raise RuntimeError(f"Empty or invalid result: {path}")
        result["run_id"] = run_id
        partial.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        partial.replace(path)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "prepare":
        print(ensure_shards(Path(args[0]), args[1], int(args[2])))
    elif mode == "run":
        run_job(args)
    else:
        raise SystemExit("Expected prepare or run")
