#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sobe marcos de checkpoint da Natacha para o Hugging Face Hub.

Os checkpoints de pre-treino 16k (512d/8L) tem ~335 MB cada. O treino local
mantem so os 3 ultimos em disco (--keep 3), entao este script e o "hook" que
preserva os marcos maiores (25M, 50M, ... tokens) fora da maquina.

Funcionamento:

- varre ``--save-dir`` procurando ``ckpt_tok*.bin``;
- para cada marco (em tokens), escolhe o checkpoint *mais antigo que ja passou*
  do marco (o primeiro cruzamento) e envia ``.bin`` + ``.bin.json`` (+ estado,
  quando corresponde);
- registra o que ja foi enviado em ``--ledger`` (JSON local), entao rodar de
  novo e idempotente;
- ``--loop S`` fica observando a pasta a cada S segundos (hook de treino).

Token: lido de ``$HF_TOKEN`` (ou ``$HUGGINGFACE_TOKEN``). Nunca passe o token
por argumento de linha de comando: ele fica no historico do shell e no log.

Uso:
  export HF_TOKEN=hf_...
  python3 scripts/treino/subir_marcos_hf.py \\
      --save-dir ckpts --repo-id usuario/natacha-16k \\
      --marcos 270000000,280000000,290000000,300000000,325000000,350000000,375000000,400000000 \\
      --private

  # como hook, rodando a cada 10 min enquanto o treino grava checkpoints:
  python3 scripts/treino/subir_marcos_hf.py --save-dir ckpts \\
      --repo-id usuario/natacha-16k --loop 600
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PADRAO_CKPT = re.compile(r"^ckpt_tok(\d+)\.bin$")


def sha256_arquivo(path: Path, bloco: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bloco)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ler_ledger(path: Path) -> dict:
    if not path.exists():
        return {"marcos": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"marcos": {}}


def gravar_ledger(path: Path, dados: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dados, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def listar_checkpoints(save_dir: Path) -> list[tuple[int, Path]]:
    itens: list[tuple[int, Path]] = []
    if not save_dir.is_dir():
        return itens
    for p in save_dir.iterdir():
        m = PADRAO_CKPT.match(p.name)
        if not m:
            continue
        if not p.is_file():
            continue
        itens.append((int(m.group(1)), p))
    itens.sort(key=lambda x: x[0])
    return itens


def escolher_marco(ckpts: list[tuple[int, Path]], marco: int):
    """Primeiro checkpoint que alcancou o marco (menor tok >= marco)."""
    for tok, p in ckpts:
        if tok >= marco:
            return tok, p
    return None


def token_do_ambiente(env: str) -> str:
    for nome in (env, "HF_TOKEN", "HUGGINGFACE_TOKEN"):
        valor = os.environ.get(nome, "").strip()
        if valor:
            return valor
    return ""


def formatar_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def processar(args, api, token: str) -> int:
    save_dir = Path(args.save_dir)
    ledger_path = Path(args.ledger) if args.ledger else save_dir / "subidos_hf.json"
    ledger = ler_ledger(ledger_path)
    marcos = [int(m) for m in args.marcos.split(",") if m.strip()]
    ckpts = listar_checkpoints(save_dir)
    if not ckpts:
        print(f"[hf] nenhum ckpt_tok*.bin em {save_dir}", flush=True)
        return 0

    enviados = 0
    falhas = 0
    if not args.dry_run:
        try:
            api.create_repo(repo_id=args.repo_id, token=token,
                            private=args.private, exist_ok=True)
        except Exception as e:  # noqa: BLE001 - reporta e aborta o ciclo
            print(f"[hf] ERRO ao criar/abrir repo {args.repo_id}: {e}",
                  file=sys.stderr, flush=True)
            return 1
    for marco in marcos:
        chave = str(marco)
        if chave in ledger["marcos"] and not args.forcar:
            print(f"[hf] marco {formatar_tok(marco)} ja enviado "
                  f"({ledger['marcos'][chave].get('arquivo')}); pulando",
                  flush=True)
            continue
        escolha = escolher_marco(ckpts, marco)
        if escolha is None:
            print(f"[hf] marco {formatar_tok(marco)} ainda nao alcancado "
                  f"(ultimo={formatar_tok(ckpts[-1][0])})", flush=True)
            continue
        tok, ckpt = escolha
        arquivos = [ckpt, Path(str(ckpt) + ".json")]
        estado = save_dir / "estado.json"
        if estado.exists():
            try:
                st = json.loads(estado.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                st = {}
            if st.get("checkpoint") in (str(ckpt), ckpt.name):
                arquivos.append(estado)
        arquivos = [a for a in arquivos if a.exists()]

        destino = f"{args.path_in_repo.rstrip('/')}/{ckpt.name}"

        print(f"[hf] marco {formatar_tok(marco)} -> {ckpt.name} "
              f"({formatar_tok(tok)})", flush=True)
        registro = {
            "arquivo": ckpt.name,
            "tokens": tok,
            "repo_id": args.repo_id,
            "path_in_repo": destino,
            "sha256": sha256_arquivo(ckpt),
            "enviado_em": datetime.now(timezone.utc).isoformat(),
            "arquivos": [],
        }
        if args.dry_run:
            print(f"[hf] dry-run: enviaria {[a.name for a in arquivos]}",
                  flush=True)
            continue
        ok = True
        for a in arquivos:
            if a == ckpt:
                path_repo = destino
            elif a.name.startswith(ckpt.name):
                path_repo = destino + a.name[len(ckpt.name):]
            else:
                # estado.json compartilhado -> nome unico por marco no repo
                path_repo = (f"{args.path_in_repo.rstrip('/')}/"
                             f"estado_{ckpt.stem}.json")
            try:
                api.upload_file(path_or_fileobj=str(a), path_in_repo=path_repo,
                                repo_id=args.repo_id, token=token)
                registro["arquivos"].append(path_repo)
                print(f"[hf]   ok {path_repo}", flush=True)
            except Exception as e:  # noqa: BLE001
                ok = False
                falhas += 1
                print(f"[hf]   ERRO {a.name}: {e}", file=sys.stderr, flush=True)
        if ok:
            ledger["marcos"][chave] = registro
            gravar_ledger(ledger_path, ledger)
            enviados += 1
    if enviados or falhas:
        print(f"[hf] ciclo: {enviados} marco(s) enviado(s), {falhas} falha(s) de upload", flush=True)
    return 1 if falhas else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-dir", required=True,
                    help="pasta com ckpt_tok*.bin (a mesma do treino)")
    ap.add_argument("--repo-id", required=True,
                    help="repo do Hugging Face, ex.: usuario/natacha-16k")
    ap.add_argument("--marcos",
                    default="270000000,280000000,290000000,300000000,"
                            "325000000,350000000,375000000,400000000",
                    help="tokens dos marcos, separados por virgula")
    ap.add_argument("--path-in-repo", default="checkpoints")
    ap.add_argument("--ledger", default="",
                    help="JSON de controle (default: <save-dir>/subidos_hf.json)")
    ap.add_argument("--token-env", default="HF_TOKEN",
                    help="variavel de ambiente com o token")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--forcar", action="store_true",
                    help="reenvia mesmo marcos ja registrados no ledger")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--loop", type=int, default=0,
                    help="0 = roda uma vez; >0 = observa a pasta a cada N s")
    args = ap.parse_args()

    token = token_do_ambiente(args.token_env)
    if not token and not args.dry_run:
        print(f"[hf] ERRO: defina ${args.token_env} (ou HF_TOKEN) com o token "
              f"do Hugging Face.", file=sys.stderr)
        return 2

    api = None
    if not args.dry_run:
        try:
            from huggingface_hub import HfApi  # noqa: WPS433 (import tardio)
        except ImportError:
            print("[hf] ERRO: instale huggingface_hub "
                  "(pip install huggingface_hub).", file=sys.stderr)
            return 2
        api = HfApi()

    if args.loop <= 0:
        return processar(args, api, token)

    print(f"[hf] observando {args.save_dir} a cada {args.loop}s (Ctrl+C sai)",
          flush=True)
    try:
        while True:
            rc = processar(args, api, token)
            if rc != 0:
                print(f"[hf] ciclo com falha (rc={rc}); tentando de novo em "
                      f"{args.loop}s", file=sys.stderr, flush=True)
            time.sleep(args.loop)
    except KeyboardInterrupt:
        print("\n[hf] encerrado.", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
