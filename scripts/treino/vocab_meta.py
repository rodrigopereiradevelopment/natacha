#!/usr/bin/env python3
"""Metadados de reprodutibilidade do vocabulário BPE.

Usado por ``train_bpe.py`` e disponível como CLI:

    python3 scripts/treino/vocab_meta.py \
        --corpus dados/embeddings/holdout/fase6/treino.txt \
        --vocab-size 8000 \
        --model-dir dados/embeddings/holdout/fase6/bpe

O arquivo gerado é ``<model_dir>/vocab.meta.json`` com:

- ``corpus_sha256``: sha256 do corpus de entrada (não do arquivo temporário);
- ``vocab_size``: tamanho efetivo do vocabulário treinado;
- ``date``: timestamp ISO 8601 em UTC;
- ``corpus_path``: caminho do corpus de entrada;
- ``git_commit``: saída de ``git rev-parse HEAD`` (ou ``null``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    """sha256 de um arquivo, lido em blocos para não carregar tudo na RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(cwd: Path | None = None) -> str | None:
    """Commit atual (git rev-parse HEAD), ou None se não for um repo git."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def build_meta(corpus: Path, vocab_size: int, model_dir: Path) -> dict:
    """Monta o dicionário de metadados (sem gravar)."""
    return {
        "corpus_sha256": sha256_file(corpus),
        "vocab_size": int(vocab_size),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_path": str(corpus),
        "git_commit": git_commit(),
    }


def write_meta(model_dir: Path, meta: dict) -> Path:
    """Grava ``<model_dir>/vocab.meta.json`` e devolve o caminho."""
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "vocab.meta.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Gera vocab.meta.json.")
    ap.add_argument("--corpus", type=Path, required=True,
                    help="Corpus de entrada usado no treino do BPE")
    ap.add_argument("--vocab-size", type=int, required=True,
                    help="Tamanho efetivo do vocabulário treinado")
    ap.add_argument("--model-dir", type=Path, required=True,
                    help="Diretório onde vocab.meta.json será gravado")
    args = ap.parse_args()

    meta = build_meta(args.corpus, args.vocab_size, args.model_dir)
    path = write_meta(args.model_dir, meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"Meta salvo em: {path}")


if __name__ == "__main__":
    main()
