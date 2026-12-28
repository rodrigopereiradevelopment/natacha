#!/usr/bin/env python3
"""Compara dois checkpoints NATC v1 (.bin) tensor a tensor (streaming).

Usado no teste comparativo 1 GPU vs 2 GPUs (--gpus 1/2): os pesos devem ficar
dentro da tolerancia float32 (max_abs e max_rel no mesmo criterio dos gates
P8/P9: rel = |a-b| / (1 + |b|)). Tambem confere finitude e formato.

A leitura e feita em blocos para nao carregar os ~42M parametros (335 MB por
checkpoint) como objetos Python na memoria.
"""
import argparse
import math
import struct
import sys

CHUNK_VALS = 65536  # 512 KB por bloco/sentido


def read_i32(f, path):
    b = f.read(4)
    if len(b) != 4:
        raise ValueError(f"{path}: EOF ao ler int32")
    return struct.unpack("<i", b)[0]


def read_header(f, path):
    magic = read_i32(f, path)
    version = read_i32(f, path)
    vocab = read_i32(f, path)
    dim = read_i32(f, path)
    layers = read_i32(f, path)
    max_seq = read_i32(f, path)
    if magic != 0x4E415443:
        raise ValueError(f"{path}: magic invalido 0x{magic & 0xffffffff:08x}")
    if version != 1:
        raise ValueError(f"{path}: versao nao suportada {version}")
    if vocab <= 0 or dim <= 0 or layers <= 0 or max_seq <= 0:
        raise ValueError(f"{path}: cabecalho invalido")
    return {"vocab": vocab, "dim": dim, "layers": layers, "max_seq": max_seq}


def compare_tensor(fa, fb, pa, pb, name, state):
    rows_a = read_i32(fa, pa)
    cols_a = read_i32(fa, pa)
    rows_b = read_i32(fb, pb)
    cols_b = read_i32(fb, pb)
    if (rows_a, cols_a) != (rows_b, cols_b):
        raise ValueError(
            f"tensor {name}: dimensao difere ({rows_a}x{cols_a} vs "
            f"{rows_b}x{cols_b})")
    if rows_a < 0 or cols_a < 0:
        raise ValueError(f"tensor {name}: dimensao negativa {rows_a}x{cols_a}")
    n = rows_a * cols_a
    restante = n
    while restante > 0:
        q = min(restante, CHUNK_VALS)
        na_bytes = 8 * q
        da = fa.read(na_bytes)
        db = fb.read(na_bytes)
        if len(da) != na_bytes:
            raise ValueError(f"{pa}: EOF no tensor {name}")
        if len(db) != na_bytes:
            raise ValueError(f"{pb}: EOF no tensor {name}")
        va = struct.unpack("<" + "d" * q, da)
        vb = struct.unpack("<" + "d" * q, db)
        for x, y in zip(va, vb):
            if not math.isfinite(x) or not math.isfinite(y):
                state["finite"] = False
                d = math.inf
                rel = math.inf
            else:
                d = abs(x - y)
                rel = d / (1.0 + abs(y))
            if d > state["worst_abs"]:
                state["worst_abs"] = d
                state["worst_name"] = name
            if rel > state["worst_rel"]:
                state["worst_rel"] = rel
        restante -= q
    state["tensores"] += 1
    state["valores"] += n


def compare_natc(pa, pb, tol_abs, tol_rel):
    with open(pa, "rb") as fa, open(pb, "rb") as fb:
        ha = read_header(fa, pa)
        hb = read_header(fb, pb)
        if ha != hb:
            raise ValueError(f"cabecalhos incompativeis: {ha} vs {hb}")
        dim = ha["dim"]
        layers = ha["layers"]
        state = {
            "finite": True,
            "worst_abs": 0.0,
            "worst_rel": 0.0,
            "worst_name": "",
            "tensores": 0,
            "valores": 0,
        }

        def add(name):
            compare_tensor(fa, fb, pa, pb, name, state)

        add("emb")
        add("pos_emb")
        add("final_ln.g")
        add("final_ln.beta")
        add("lm_head.W")
        add("lm_head.b")
        for l in range(layers):
            blk_dim_a = read_i32(fa, pa)
            blk_ff_a = read_i32(fa, pa)
            blk_dim_b = read_i32(fb, pb)
            blk_ff_b = read_i32(fb, pb)
            if (blk_dim_a, blk_ff_a) != (blk_dim_b, blk_ff_b):
                raise ValueError(
                    f"bloco {l}: cabecalho difere ({blk_dim_a},{blk_ff_a} vs "
                    f"{blk_dim_b},{blk_ff_b})")
            if blk_dim_a != dim or blk_ff_a <= 0:
                raise ValueError(
                    f"bloco {l} invalido ({blk_dim_a},{blk_ff_a})")
            for suffix in (
                "q_proj.W", "q_proj.b",
                "k_proj.W", "k_proj.b",
                "v_proj.W", "v_proj.b",
                "out_proj.W", "out_proj.b",
                "fc1.W", "fc1.b",
                "fc2.W", "fc2.b",
                "ln1.g", "ln1.beta",
                "ln2.g", "ln2.beta",
            ):
                add(f"blk{l}.{suffix}")
        if fa.read(1) != b"":
            raise ValueError(f"{pa}: bytes residuais ao final")
        if fb.read(1) != b"":
            raise ValueError(f"{pb}: bytes residuais ao final")

    ok = (state["finite"] and
          state["worst_abs"] <= tol_abs and
          state["worst_rel"] <= tol_rel)
    print(f"tensores={state['tensores']} valores={state['valores']} "
          f"finite={state['finite']}")
    print(f"max_abs={state['worst_abs']:.9g} "
          f"(tensor {state['worst_name']}) tol={tol_abs:.3g}")
    print(f"max_rel={state['worst_rel']:.9g} tol={tol_rel:.3g}")
    print("OK" if ok else "FALHOU")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol-abs", type=float, default=1e-5)
    ap.add_argument("--tol-rel", type=float, default=1e-5)
    args = ap.parse_args()
    try:
        ok = compare_natc(args.a, args.b, args.tol_abs, args.tol_rel)
    except Exception as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
