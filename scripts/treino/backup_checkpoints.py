#!/usr/bin/env python3
# scripts/treino/backup_checkpoints.py
#
# Backup incremental de checkpoints NATC para armazenamento persistente.
#
# O /kaggle/working e volatil: se a sessao cair, os .bin somem. Este script
# copia os checkpoints para um destino persistente (Google Drive montado,
# diretorio de saida de Kaggle Dataset, etc.) de forma atomica (tmp + rename),
# evitando arquivos parciais. Tambem poda os marcos antigos no destino.
#
# Uso one-shot (rode ao final de cada sessao, ou entre checkpoints):
#   python3 scripts/treino/backup_checkpoints.py \
#       --origem /kaggle/working \
#       --destino /content/drive/MyDrive/natacha/ckpts \
#       --manter 3
#
# Uso em vigia (deixe rodando numa celula em paralelo ao treino):
#   python3 scripts/treino/backup_checkpoints.py \
#       --origem /kaggle/working \
#       --destino /content/drive/MyDrive/natacha/ckpts \
#       --manter 3 --watch --intervalo 60
#
# O destino precisa estar no mesmo sistema de arquivos do tmp de copia (o
# proprio diretorio de destino), o que e sempre verdade porque o tmp fica ao
# lado do arquivo final.

from __future__ import annotations

import argparse
import os
import re
import shutil
import time
from pathlib import Path

# <prefixo>_tok_<gtok>.bin
RE_TOK = re.compile(r"^(?P<prefixo>.+)_tok_(?P<tok>\d+)\.bin$")


def arquivos_checkpoint(origem: Path, filtro: str | None):
    for p in sorted(origem.iterdir()):
        if not p.is_file():
            continue
        if not (p.name.endswith(".bin") or p.name.endswith(".bin.json")):
            continue
        if filtro and not p.name.startswith(filtro):
            continue
        yield p


def copiar_atomico(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return True
    except Exception as exc:  # noqa: BLE001 - queremos seguir em frente
        print(f"[backup] ERRO copiando {src} -> {dst}: {exc}", flush=True)
        try:
            tmp.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
        return False


def podar(destino: Path, filtro: str | None, manter: int) -> None:
    if manter <= 0:
        return

    grupos: dict[str, list[tuple[int, Path]]] = {}
    for p in destino.iterdir():
        if not p.is_file():
            continue
        m = RE_TOK.match(p.name)
        if not m:
            continue
        if filtro and not p.name.startswith(filtro):
            continue
        grupos.setdefault(m.group("prefixo"), []).append((int(m.group("tok")), p))

    for prefixo, itens in grupos.items():
        itens.sort(key=lambda item: item[0], reverse=True)
        for _, p in itens[manter:]:
            for alvo in (p, p.with_name(p.name + ".json")):
                try:
                    if alvo.exists():
                        alvo.unlink()
                        print(f"[backup] podado no destino: {alvo}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"[backup] AVISO: nao consegui podar {alvo}: {exc}",
                          flush=True)


def sincronizar(origem: Path, destino: Path, filtro: str | None,
                manter: int, copiados: dict[str, tuple[int, int]]) -> int:
    """Copia arquivos novos/alterados. Devolve quantos foram copiados."""
    n = 0
    for src in arquivos_checkpoint(origem, filtro):
        st = src.stat()
        assinatura = (st.st_mtime_ns, st.st_size)
        if copiados.get(src.name) == assinatura:
            continue
        dst = destino / src.name
        if dst.exists():
            try:
                dstat = dst.stat()
                if (dstat.st_size == st.st_size and
                        dstat.st_mtime_ns == st.st_mtime_ns):
                    copiados[src.name] = assinatura
                    continue
            except OSError:
                pass
        if copiar_atomico(src, dst):
            copiados[src.name] = assinatura
            n += 1
            print(f"[backup] {src.name} -> {dst}", flush=True)

    podar(destino, filtro, manter)
    return n


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Backup incremental de checkpoints NATC.")
    ap.add_argument("--origem", type=Path, default=Path("/kaggle/working"),
                    help="Diretorio onde o treino grava os checkpoints")
    ap.add_argument("--destino", type=Path, required=True,
                    help="Diretorio persistente de backup (Drive/Dataset)")
    ap.add_argument("--prefixo", default=None,
                    help="Filtra arquivos por prefixo (ex.: natacha_1b)")
    ap.add_argument("--manter", type=int, default=3,
                    help="Marcos _tok_ a manter no destino (padrao: 3)")
    ap.add_argument("--watch", action="store_true",
                    help="Fica rodando e sincroniza a cada --intervalo segundos")
    ap.add_argument("--intervalo", type=float, default=60.0,
                    help="Intervalo do --watch em segundos (padrao: 60)")
    args = ap.parse_args()

    origem = args.origem.expanduser().resolve()
    destino = args.destino.expanduser().resolve()

    if not origem.is_dir():
        print(f"Erro: origem nao encontrada: {origem}")
        return 1
    if origem == destino:
        print("Erro: --origem e --destino sao o mesmo diretorio.")
        return 2
    destino.mkdir(parents=True, exist_ok=True)

    print(f"[backup] origem={origem} destino={destino} manter={args.manter}",
          flush=True)

    copiados: dict[str, tuple[int, int]] = {}

    if not args.watch:
        n = sincronizar(origem, destino, args.prefixo, args.manter, copiados)
        print(f"[backup] concluido: {n} arquivo(s) copiado(s)", flush=True)
        return 0

    print(f"[backup] modo vigia: intervalo {args.intervalo}s (Ctrl+C para sair)",
          flush=True)
    try:
        while True:
            sincronizar(origem, destino, args.prefixo, args.manter, copiados)
            time.sleep(max(1.0, args.intervalo))
    except KeyboardInterrupt:
        print("\n[backup] encerrado pelo usuario.", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
