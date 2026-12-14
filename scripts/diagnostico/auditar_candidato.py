#!/usr/bin/env python3
# scripts/diagnostico/auditar_candidato.py
# Uso: python3 scripts/diagnostico/auditar_candidato.py --repo org/nome --n 100 --seed 42 --max-docs 200000
# Requer: pip install huggingface_hub datasets
#
# Este script MEDE e REPORTA. Não classifica L/R/P/D, não descarta linhas,
# não escolhe corpus. A decisão depende de leitura manual + licença verificada.

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

VERSAO_SCRIPT = "auditar_candidato_v2"
UI_MARKERS_VERSION = "ui_markers_v2_triagem"
# Métricas de TRIAGEM, não de decisão. Falsos positivos são esperados.
UI_MARKERS = [
    "leia mais", "compartilhe", "tags", "menu",
    "assine", "publicidade", "rss", "cookies",
    "compartilhar", "política de privacidade", "faça login",
]
TEXT_COLUMNS = ["text", "content", "texto", "document", "body"]


class AuditoriaErro(Exception):
    pass


def card_license(repo_id: str) -> dict:
    from huggingface_hub import DatasetCard, ModelCard

    info = {
        "repo": repo_id,
        "license_tag": None,
        "license_section": "",
        "license_found_in_text": False,
        "card_status": "ok",
        "card_error": None,
    }
    card = None
    try:
        card = DatasetCard.load(repo_id)
    except Exception as e_ds:
        try:
            card = ModelCard.load(repo_id)
            info["card_status"] = "model_card_usado"
        except Exception as e_md:
            info["card_status"] = "erro"
            info["card_error"] = f"dataset: {e_ds} | model: {e_md}"
            return info

    text = card.text or ""
    info["license_tag"] = (card.data or {}).get("license")
    m = re.search(r"(?im)^#+\s*(licen[çc]a|license)\s*\n(.+?)(?=^#|\Z)", text, re.S)
    if m:
        info["license_section"] = m.group(2).strip()[:2000]
    info["license_found_in_text"] = bool(info["license_section"])
    if re.search(r"(?i)\blicen[çc]a\b|\blicense\b", text):
        info["license_mencionada_no_texto"] = True
    return info


def sample_lines(repo_id: str, n: int, seed: int, max_docs: int) -> dict:
    from datasets import load_dataset

    try:
        ds = load_dataset(repo_id, split="train", streaming=True)
    except Exception as e:
        raise AuditoriaErro(f"falha ao abrir dataset: {e}") from e

    rng = random.Random(seed)
    reservoir: list[str] = []
    seen = 0
    docs = 0
    colunas_ok = None

    for row in ds:
        if docs >= max_docs:
            break
        docs += 1
        if colunas_ok is None:
            colunas_ok = next((c for c in TEXT_COLUMNS if c in row), None)
            if colunas_ok is None:
                raise AuditoriaErro(
                    f"nenhuma coluna de texto em {TEXT_COLUMNS}; colunas disponíveis: {list(row.keys())}"
                )
        text = row.get(colunas_ok) or ""
        for line in str(text).splitlines():
            line = line.strip()
            if not line:
                continue
            seen += 1
            if len(reservoir) < n:
                reservoir.append(line)
            else:
                j = rng.randint(0, seen - 1)
                if j < n:
                    reservoir[j] = line

    if colunas_ok is None:
        raise AuditoriaErro("dataset vazio ou sem documentos")

    return {
        "lines": reservoir,
        "coluna_texto": colunas_ok,
        "docs_lidos": docs,
        "linhas_elegiveis_vistas": seen,
        "limite_max_docs": max_docs,
        "amostragem": "reservoir sobre os primeiros max_docs documentos (NÃO é amostra do corpus inteiro)",
    }


def metrics(lines: list[str]) -> dict:
    n = len(lines)
    if n == 0:
        return {"n": 0}
    short = sum(1 for l in lines if len(l.split()) < 10)
    urls = sum(1 for l in lines if re.search(r"https?://", l))
    ui = sum(1 for l in lines if any(m in l.lower() for m in UI_MARKERS))
    upper = 0
    for l in lines:
        letters = [c for c in l if c.isalpha()]
        if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.6:
            upper += 1
    seen, dup = set(), 0
    for l in lines:
        if l in seen:
            dup += 1
        else:
            seen.add(l)
    return {
        "n": n,
        "short_lt10": short,
        "dup_exact": dup,
        "urls": urls,
        "ui_markers_triagem": ui,
        "upper_gt_0.6": upper,
        "ui_markers_version": UI_MARKERS_VERSION,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-docs", type=int, default=200000)
    ap.add_argument("--out", type=Path, default=Path("dados/diagnostico"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    safe = args.repo.replace("/", "__")
    sample_path = args.out / f"amostra_{safe}_seed{args.seed}.txt"

    report = {
        "versao_script": VERSAO_SCRIPT,
        "repo": args.repo,
        "seed": args.seed,
        "n_solicitado": args.n,
        "status": "pendente_leitura_manual",
        "licenca": card_license(args.repo),
    }

    try:
        amostra = sample_lines(args.repo, args.n, args.seed, args.max_docs)
    except AuditoriaErro as e:
        report["status"] = "erro_amostragem"
        report["erro"] = str(e)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        report_path = args.out / f"relatorio_{safe}.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        sys.exit(1)

    lines = amostra["lines"]
    sample_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sample_hash = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()

    report.update({
        "amostra": {k: v for k, v in amostra.items() if k != "lines"},
        "sample_path": str(sample_path),
        "sample_sha256": sample_hash,
        "metricas_triagem": metrics(lines),
    })

    report_path = args.out / f"relatorio_{safe}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
