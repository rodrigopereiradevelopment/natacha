#!/usr/bin/env python3
"""
Chat terminal com a Natacha usando o Transformer com ATENÇÃO 2D EM EIGEN.

Implementa o forward do Transformer pequeno (4L/256d/4h) em numpy, com a
mesma arquitetura do main_train_eigen.cpp (atenção causal validada).

Carrega o vocab BPE e opcionalmente pesos salvos (output_pesos.json).
Se nao houver pesos, inicia aleatoriamente (modelo "virgem" - so gera
texto estruturado mas ainda nao aprendeu).

Comandos:
  <mensagem qualquer> -> a Natacha responde gerando texto
  'sugerir X'         -> mostra as 5 palavras mais similares (pelo vocab)
  'exit' / 'quit'     -> sai
  'ajuda'             -> esta mensagem
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
VOCAB_PATH = Path("dados/embeddings/holdout/fase6/bpe/vocab.json")
PESOS_PATH = Path("dados/embeddings/output_pesos.json")

# ---------------------------------------------------------------------------
# Tokenizador BPE simples (mesmo do main_train_eigen.cpp)
# ---------------------------------------------------------------------------
class BPETokenizer:
    def __init__(self, vocab_path: Path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.vocab = {k: int(v) for k, v in raw.items()}
        self.id_to_token = {int(v): k for k, v in self.vocab.items()}
        self.vocab_size = max(self.vocab.values()) + 1
        self.unk_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.pad_id = 3

    def encode(self, text: str) -> list[int]:
        ids = [self.bos_id]
        word = ""
        for ch in text:
            if ch.isspace():
                if word:
                    ids.append(self.vocab.get(word, self.unk_id))
                    word = ""
            else:
                word += ch
        if word:
            ids.append(self.vocab.get(word, self.unk_id))
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        parts = []
        for i in ids:
            if i in (self.bos_id, self.eos_id, self.pad_id):
                continue
            parts.append(self.id_to_token.get(i, ""))
        return " ".join(parts)


# ---------------------------------------------------------------------------
# Camadas do Transformer (numpy)
# ---------------------------------------------------------------------------
def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    ta = np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)
    tv = np.tanh(ta)
    return 0.5 * (1.0 + tv) + 0.5 * x * (1.0 - tv ** 2) * np.sqrt(2.0 / np.pi) * (1.0 + 3.0 * 0.044715 * x ** 2)


def softmax_rows(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


class Linear:
    def __init__(self, in_f: int, out_f: int, W: np.ndarray | None = None, b: np.ndarray | None = None):
        self.in_f = in_f
        self.out_f = out_f
        if W is None:
            scale = np.sqrt(6.0 / (in_f + out_f))
            rng = np.random.default_rng(42)
            self.W = rng.uniform(-scale, scale, (out_f, in_f))
        else:
            self.W = np.array(W, dtype=np.float64)
        self.b = np.zeros(out_f) if b is None else np.array(b, dtype=np.float64).reshape(-1)

    def forward(self, X: np.ndarray) -> np.ndarray:
        # X: [..., in_f]  ->  [..., out_f]
        return X @ self.W.T + self.b

    def forward_vec(self, x: np.ndarray) -> np.ndarray:
        return self.W @ x + self.b


class LayerNorm:
    def __init__(self, dim: int, g: np.ndarray | None = None, beta: np.ndarray | None = None):
        self.dim = dim
        self.g = np.ones(dim) if g is None else np.array(g, dtype=np.float64).reshape(-1)
        self.beta = np.zeros(dim) if beta is None else np.array(beta, dtype=np.float64).reshape(-1)

    def forward(self, X: np.ndarray) -> np.ndarray:
        mean = X.mean(axis=-1, keepdims=True)
        var = X.var(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + 1e-5)
        return (X - mean) * inv_std * self.g + self.beta


class AttentionEigen:
    """Single-head attention causal com máscara (mesma lógica do attention_eigen.cpp)."""
    def __init__(self, dim: int,
                 Wq: np.ndarray | None = None, Wk: np.ndarray | None = None,
                 Wv: np.ndarray | None = None, Wo: np.ndarray | None = None):
        self.dim = dim
        self.q_proj = Linear(dim, dim, Wq)
        self.k_proj = Linear(dim, dim, Wk)
        self.v_proj = Linear(dim, dim, Wv)
        self.out_proj = Linear(dim, dim, Wo)

    def forward(self, X: np.ndarray) -> np.ndarray:
        # X: [seq, dim]
        Q = self.q_proj.forward(X)      # [seq, dim]
        K = self.k_proj.forward(X)      # [seq, dim]
        V = self.v_proj.forward(X)      # [seq, dim]

        scores = (Q @ K.T) / np.sqrt(self.dim)     # [seq, seq]

        # Máscara causal
        seq = scores.shape[0]
        mask = np.triu(np.ones((seq, seq), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)

        A = softmax_rows(scores)            # [seq, seq]
        attn_out = A @ V                    # [seq, dim]
        return self.out_proj.forward(attn_out)


class Block:
    def __init__(self, dim: int, ff_dim: int,
                 Wq=None, Wk=None, Wv=None, Wo=None,
                 W1=None, b1=None, W2=None, b2=None,
                 g1=None, beta1=None, g2=None, beta2=None):
        self.attn = AttentionEigen(dim, Wq, Wk, Wv, Wo)
        self.fc1 = Linear(dim, ff_dim, W1, b1)
        self.fc2 = Linear(ff_dim, dim, W2, b2)
        self.ln1 = LayerNorm(dim, g1, beta1)
        self.ln2 = LayerNorm(dim, g2, beta2)

    def forward(self, X: np.ndarray) -> np.ndarray:
        # LN1 -> Attention -> Residual
        ln1o = self.ln1.forward(X)
        attn_out = self.attn.forward(ln1o)
        res1 = X + attn_out

        # LN2 -> FF -> Residual
        ln2o = self.ln2.forward(res1)
        hid = gelu(self.fc1.forward(ln2o))
        ff_out = self.fc2.forward(hid)
        return res1 + ff_out


class TransformerModel:
    def __init__(self, vocab_size: int, dim: int = 256, layers: int = 4,
                 max_seq: int = 128, ff_dim: int = 1024,
                 pesos: dict | None = None):
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_seq = max_seq

        # Embeddings
        if pesos and "emb" in pesos:
            self.emb = np.array(pesos["emb"], dtype=np.float64)
            self.pos_emb = np.array(pesos["pos_emb"], dtype=np.float64)
        else:
            rng = np.random.default_rng(42)
            self.emb = rng.normal(0, 0.02, (vocab_size, dim))
            self.pos_emb = rng.normal(0, 0.02, (max_seq, dim))

        # Blocos
        self.blocks = []
        for i in range(layers):
            blk_pesos = None
            if pesos and "blocks" in pesos and str(i) in pesos["blocks"]:
                blk_pesos = pesos["blocks"][str(i)]
            self.blocks.append(Block(dim, ff_dim,
                                     Wq=blk_pesos.get("Wq") if blk_pesos else None,
                                     Wk=blk_pesos.get("Wk") if blk_pesos else None,
                                     Wv=blk_pesos.get("Wv") if blk_pesos else None,
                                     Wo=blk_pesos.get("Wo") if blk_pesos else None,
                                     W1=blk_pesos.get("W1") if blk_pesos else None,
                                     b1=blk_pesos.get("b1") if blk_pesos else None,
                                     W2=blk_pesos.get("W2") if blk_pesos else None,
                                     b2=blk_pesos.get("b2") if blk_pesos else None,
                                     g1=blk_pesos.get("g1") if blk_pesos else None,
                                     beta1=blk_pesos.get("beta1") if blk_pesos else None,
                                     g2=blk_pesos.get("g2") if blk_pesos else None,
                                     beta2=blk_pesos.get("beta2") if blk_pesos else None))

        # Final LN + LM head
        self.final_ln = LayerNorm(dim)
        self.lm_head = Linear(dim, vocab_size)

    def forward(self, ids: list[int]) -> np.ndarray:
        """ids: lista de token ids (inclui BOS no inicio). Retorna logits [seq-1, vocab]."""
        seq = len(ids)
        X = np.zeros((seq, self.dim), dtype=np.float64)
        for i, tok in enumerate(ids):
            tok = tok if 0 <= tok < self.vocab_size else 0
            X[i] = self.emb[tok] + self.pos_emb[i]

        h = X
        for blk in self.blocks:
            h = blk.forward(h)

        h = self.final_ln.forward(h)
        logits = self.lm_head.forward(h)          # [seq, vocab]
        return logits[:-1]                        # preve o proximo token

    def generate(self, prompt_ids: list[int], max_new: int = 50,
                 temp: float = 0.8, rng_seed: int = 42) -> list[int]:
        rng = np.random.default_rng(rng_seed)
        gen = list(prompt_ids)
        for _ in range(max_new):
            logits = self.forward(gen)
            if logits.shape[0] == 0:
                break
            lg = logits[-1] / temp
            lg = lg - lg.max()
            e = np.exp(lg)
            p = e / e.sum()
            nxt = int(rng.choice(len(p), p=p))
            if nxt == 2:  # EOS
                break
            gen.append(nxt)
        return gen


# ---------------------------------------------------------------------------
# Carregamento de pesos (opcional)
# ---------------------------------------------------------------------------
def carregar_pesos(caminho: Path) -> dict | None:
    if not caminho.is_file():
        return None
    with open(caminho, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
def main() -> None:
    # Carrega vocab
    if not VOCAB_PATH.is_file():
        print(f"Erro: vocab nao encontrado em {VOCAB_PATH}", file=sys.stderr)
        sys.exit(1)
    tokenizer = BPETokenizer(VOCAB_PATH)
    print(f"Vocab carregado: {tokenizer.vocab_size} tokens")

    # Carrega pesos (opcional)
    pesos = carregar_pesos(PESOS_PATH)
    if pesos:
        print(f"Pesos carregados de {PESOS_PATH}")
    else:
        print(f"Nenhum peso em {PESOS_PATH} - modelo iniciado aleatoriamente")

    modelo = TransformerModel(tokenizer.vocab_size, pesos=pesos)

    print("\n=== Chat Natacha (Transformer + Atencao Eigen 2D) ===")
    print("Digite uma mensagem e a Natacha responde.")
    print("Comandos: 'sugerir X', 'exit', 'quit', 'ajuda'")
    print()

    while True:
        try:
            usuario = input("Voce> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAte mais!")
            break

        if not usuario:
            continue

        lower = usuario.lower()

        if lower in {"exit", "quit"}:
            print("Ate mais!")
            break

        if lower == "ajuda":
            print("Comandos disponiveis:")
            print("  <mensagem>   -> a Natacha gera uma resposta")
            print("  sugerir X    -> mostra palavras similares (pelo vocab BPE)")
            print("  exit/quit    -> sai do chat")
            print("  ajuda        -> esta mensagem")
            continue

        if lower.startswith("sugerir "):
            termo = usuario.split(None, 1)[1]
            if termo in tokenizer.vocab:
                tid = tokenizer.vocab[termo]
                # similaridade por produto interno nas linhas da emb
                sims = modelo.emb @ modelo.emb[tid]
                top = np.argsort(-sims)[:6]
                print(f"  Similares a '{termo}':")
                for t in top:
                    if t == tid:
                        continue
                    print(f"    - {tokenizer.id_to_token.get(int(t), '')} ({sims[t]:.4f})")
            else:
                print(f"  '{termo}' nao no vocab.")
            continue

        # Gera resposta
        ids = tokenizer.encode(usuario)
        gen = modelo.generate(ids, max_new=60, temp=0.8)
        resposta = tokenizer.decode(gen[len(ids):])
        print(f"Natacha> {resposta.strip()}")


if __name__ == "__main__":
    main()
