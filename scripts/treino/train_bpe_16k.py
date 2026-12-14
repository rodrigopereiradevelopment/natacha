#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Treina o BPE 16k oficial do pre-treino (Natacha v2).

Diferencas em relacao ao `train_bpe.py` antigo:
  - vocab_size padrao 16000;
  - tokens de controle explicitos (ids fixos compativeis com o C++):
      0 <|unk|>  1 <|bos|>  2 <|eos|>  3 <|pad|>
    e simbolos definidos pelo usuario `<|user|>` / `<|assistant|>`;
  - amostra ja vem intercalada (Carolina 55% + Madras1 45%), sem shuffle
    aleatorio do sentencepiece (amostragem deterministica);
  - grava `vocab_16k.json` (oficial) + `vocab.json` (mesmo conteudo, para o
    C++), `sha256.txt` e metadados com hashes.

Saidas em --model-dir:
  bpe_16k.model / bpe_16k.vocab
  vocab_16k.json
  vocab.json
  merges.txt
  vocab.meta.json
  sha256.txt

Uso:
  python3 scripts/treino/train_bpe_16k.py \
    --input dados/embeddings/bpe_16k/amostra_tokenizer_16k.txt \
    --vocab-size 16000 \
    --model-dir dados/embeddings/bpe_16k
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

try:
    import sentencepiece as spm
except ImportError:
    print("Instalando sentencepiece...")
    subprocess.check_call([sys.executable, "-m", "pip", "install",
                           "sentencepiece", "--break-system-packages"])
    import sentencepiece as spm

PUNCT = ".,;:!?()[]{}\"«»—–…“”‘’"

SPECIAIS = {
    "unk": "<|unk|>",
    "bos": "<|bos|>",
    "eos": "<|eos|>",
    "pad": "<|pad|>",
}
USUARIO = ["<|user|>", "<|assistant|>"]


def separar_pontuacao(texto: str) -> str:
    """Separa pontuacao (mesma normalizacao do tokenizer antigo)."""
    linhas: list[str] = []
    for linha in texto.splitlines():
        separada = "".join(f" {c} " if c in PUNCT else c for c in linha)
        separada = re.sub(r"[ \t]+", " ", separada).strip()
        if separada:
            linhas.append(separada)
    return "\n".join(linhas) + ("\n" if linhas else "")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--vocab-size", type=int, default=16000)
    ap.add_argument("--model-dir", type=Path,
                    default=Path("dados/embeddings/bpe_16k"))
    ap.add_argument("--model-prefix", default="bpe_16k")
    ap.add_argument("--input-sentence-size", type=int, default=1_000_000)
    args = ap.parse_args()

    if not args.input.is_file():
        print(f"Erro: amostra nao encontrada: {args.input}", file=sys.stderr)
        return 1
    args.model_dir.mkdir(parents=True, exist_ok=True)

    texto = args.input.read_text(encoding="utf-8")
    texto_separado = separar_pontuacao(texto)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                     suffix=".txt", delete=False) as tmp:
        tmp.write(texto_separado)
        tmp_path = Path(tmp.name)

    print(f"Treinando BPE (vocab={args.vocab_size}) em {args.input}")
    print(f"Corpus normalizado: {tmp_path}")
    try:
        spm.SentencePieceTrainer.train(
            input=str(tmp_path),
            model_prefix=str(args.model_dir / args.model_prefix),
            vocab_size=args.vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            input_sentence_size=args.input_sentence_size,
            shuffle_input_sentence=False,  # amostra ja intercalada
            normalization_rule_name="nmt_nfkc",
            split_by_unicode_script=True,
            split_by_number=True,
            split_by_whitespace=True,
            treat_whitespace_as_suffix=True,
            allow_whitespace_only_pieces=True,
            remove_extra_whitespaces=True,
            add_dummy_prefix=True,
            unk_id=0, bos_id=1, eos_id=2, pad_id=3,
            unk_piece=SPECIAIS["unk"],
            bos_piece=SPECIAIS["bos"],
            eos_piece=SPECIAIS["eos"],
            pad_piece=SPECIAIS["pad"],
            user_defined_symbols=USUARIO,
            minloglevel=1,
        )

        sp = spm.SentencePieceProcessor(
            model_file=str(args.model_dir / f"{args.model_prefix}.model"))
        if sp.get_piece_size() != args.vocab_size:
            print(f"ERRO: vocab_size efetivo {sp.get_piece_size()} != "
                  f"{args.vocab_size}", file=sys.stderr)
            return 1

        esperados = {0: "<|unk|>", 1: "<|bos|>", 2: "<|eos|>", 3: "<|pad|>"}
        for pid, piece in esperados.items():
            if sp.id_to_piece(pid) != piece:
                print(f"ERRO: id {pid} = {sp.id_to_piece(pid)!r}, "
                      f"esperado {piece!r}", file=sys.stderr)
                return 1
        for piece in USUARIO:
            pid = sp.piece_to_id(piece)
            if pid == sp.unk_id():
                print(f"ERRO: simbolo de usuario ausente: {piece}",
                      file=sys.stderr)
                return 1
            print(f"  {piece}: id={pid}")

        vocab = {sp.id_to_piece(i): i for i in range(sp.get_piece_size())}
        vocab_path = args.model_dir / "vocab.json"
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)
            f.write("\n")
        oficial = args.model_dir / "vocab_16k.json"
        oficial.write_text(vocab_path.read_text(encoding="utf-8"),
                           encoding="utf-8")

        merges_path = args.model_dir / "merges.txt"
        with open(merges_path, "w", encoding="utf-8") as f:
            f.write("#version: 0.2\n")
            for i in range(sp.get_piece_size()):
                piece = sp.id_to_piece(i)
                if len(piece) > 1 and not piece.startswith("▁"):
                    f.write(f"{piece}\n")

        teste = ("A Natacha aprendeu a conversar em português. "
                 "<|user|> oi <|assistant|> olá")
        ids = sp.encode(teste, out_type=int)
        print(f"\nteste: {teste}")
        print(f"ids: {ids}")
        print(f"decode: {sp.decode(ids)!r}")

        meta = {
            "criado_em": datetime.now(timezone.utc).isoformat(),
            "vocab_size": sp.get_piece_size(),
            "model_type": "bpe",
            "input": str(args.input.resolve()),
            "input_sha256": sha256(args.input),
            "input_bytes": args.input.stat().st_size,
            "vocab_json_sha256": sha256(oficial),
            "especiais": {
                "unk": {"piece": SPECIAIS["unk"], "id": 0},
                "bos": {"piece": SPECIAIS["bos"], "id": 1},
                "eos": {"piece": SPECIAIS["eos"], "id": 2},
                "pad": {"piece": SPECIAIS["pad"], "id": 3},
                "user": {"piece": "<|user|>",
                         "id": sp.piece_to_id("<|user|>")},
                "assistant": {"piece": "<|assistant|>",
                              "id": sp.piece_to_id("<|assistant|>")},
            },
        }
        meta_path = args.model_dir / "vocab.meta.json"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        (args.model_dir / "sha256.txt").write_text(
            f"{meta['vocab_json_sha256']}  {oficial}\n", encoding="utf-8")

        print(f"\nvocab oficial: {oficial}")
        print(f"sha256: {meta['vocab_json_sha256']}")
        print(f"meta: {meta_path}")
        return 0
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
