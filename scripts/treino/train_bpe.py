#!/usr/bin/env python3
"""Treina tokenizer BPE (Byte-Pair Encoding) com sentencepiece.

O corpus de entrada passa por uma normalização que separa a pontuação
(ex.: ``gosto.`` -> ``gosto .``), preservando maiúsculas, acentos e o
restante do texto. A versão separada é gravada num arquivo temporário e é
sobre ela que o sentencepiece treina.

Saídas em ``--model-dir``:

- ``<model_prefix>.model`` / ``.vocab``;
- ``vocab.json``: ``{token: id}`` para o C++;
- ``merges.txt``: aproximação dos merges;
- ``vocab.meta.json``: sha256 do corpus de entrada, vocab_size, data,
  caminho do corpus e commit atual.

Uso:
    python3 scripts/treino/train_bpe.py \
        --input dados/embeddings/holdout/fase6/treino.txt \
        --vocab-size 8000 \
        --model-dir dados/embeddings/holdout/fase6/bpe
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# Tenta importar sentencepiece, senão instala
try:
    import sentencepiece as spm
except ImportError:
    print("Instalando sentencepiece...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "sentencepiece", "--break-system-packages"])
    import sentencepiece as spm

from vocab_meta import build_meta, write_meta

MODELO_DIR = Path("dados/embeddings/holdout/fase6/bpe")

# Pontuação que vira token separado. Apóstrofo e hífen ficam de fora para
# preservar compostos como "d'água" e "bem-estar". O ponto entre dígitos
# (ex.: "3.14") também é separado; se isso não for desejado, ajuste PUNCT.
PUNCT = ".,;:!?()[]{}\"«»—–…“”‘’"


def separar_pontuacao(texto: str) -> str:
    """Insere espaços ao redor da pontuação, linha a linha.

    Preserva maiúsculas, acentos e o conteúdo das linhas. Colapsa apenas
    espaços/tabs repetidos; quebras de linha são mantidas como fronteiras
    de frase.
    """
    linhas: list[str] = []
    for linha in texto.splitlines():
        separada = "".join(f" {c} " if c in PUNCT else c for c in linha)
        separada = re.sub(r"[ \t]+", " ", separada).strip()
        if separada:
            linhas.append(separada)
    return "\n".join(linhas) + ("\n" if linhas else "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--input", type=Path, required=True,
                        help="Corpus de treino (obrigatório)")
    parser.add_argument("--model-dir", type=Path, default=MODELO_DIR)
    parser.add_argument("--model-prefix", type=str, default="bpe_natacha")
    args = parser.parse_args()

    args.model_dir.mkdir(parents=True, exist_ok=True)

    if not args.input.is_file():
        print(f"Erro: {args.input} não encontrado.", file=sys.stderr)
        sys.exit(1)

    texto = args.input.read_text(encoding="utf-8")
    texto_separado = separar_pontuacao(texto)

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".txt", delete=False
    ) as tmp:
        tmp.write(texto_separado)
        tmp_path = Path(tmp.name)

    print(f"Treinando BPE (vocab={args.vocab_size}) em {args.input}...")
    print(f"Corpus com pontuação separada: {tmp_path}")

    try:
        spm.SentencePieceTrainer.train(
            input=str(tmp_path),
            model_prefix=str(args.model_dir / args.model_prefix),
            vocab_size=args.vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            input_sentence_size=1000000,
            shuffle_input_sentence=True,
            normalization_rule_name="nmt_nfkc",
            split_by_unicode_script=True,
            split_by_number=True,
            split_by_whitespace=True,
            treat_whitespace_as_suffix=True,
            allow_whitespace_only_pieces=True,
            remove_extra_whitespaces=True,
            add_dummy_prefix=True,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=3,
        )

        sp = spm.SentencePieceProcessor(
            model_file=str(args.model_dir / f"{args.model_prefix}.model")
        )

        # vocab.json: {token: id}
        vocab = {sp.id_to_piece(i): i for i in range(sp.get_piece_size())}
        vocab_path = args.model_dir / "vocab.json"
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)
            f.write("\n")

        # merges.txt: aproximação compatível com GPT-2
        merges_path = args.model_dir / "merges.txt"
        with open(merges_path, "w", encoding="utf-8") as f:
            f.write("#version: 0.2\n")
            for i in range(sp.get_piece_size()):
                piece = sp.id_to_piece(i)
                if len(piece) > 1 and not piece.startswith("▁"):
                    f.write(f"{piece}\n")

        meta = build_meta(args.input, sp.get_piece_size(), args.model_dir)
        meta_path = write_meta(args.model_dir, meta)

        print(f"Modelo salvo em: {args.model_dir / f'{args.model_prefix}.model'}")
        print(f"Vocab JSON: {vocab_path}")
        print(f"Merges TXT: {merges_path}")
        print(f"Tamanho do vocabulário: {sp.get_piece_size()}")
        print("Metadados:")
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        print(f"Meta JSON: {meta_path}")
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
