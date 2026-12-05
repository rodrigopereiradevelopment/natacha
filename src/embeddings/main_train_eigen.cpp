/**
 * main_train_eigen.cpp — Treino Transformer pequeno com ATENÇÃO 2D EM EIGEN.
 *
 * Integra attention_eigen::forward / backward (validada por 7 testes)
 * no treinador de next-token prediction da Natacha.
 *
 * Compilação:
 *   g++ -std=c++17 -O3 -I./src/embeddings -I./src/attention_eigen \
 *       -I/usr/include/eigen3 \
 *       src/embeddings/main_train_eigen.cpp \
 *       src/attention_eigen/attention_eigen.cpp \
 *       -o main_train_eigen -lpthread
 *
 * Uso (treino):
 *   ./main_train_eigen --treino dados/embeddings/treino_final.txt \
 *       --vocab dados/embeddings/holdout/fase6/bpe/vocab.json \
 *       --epochs 1 --batch 8 --lr 1e-3 --max-tokens 1000000
 *
 * Checkpoint periodico atomico (a cada 2 milhoes de tokens):
 *   ./main_train_eigen ... --save-pesos saida.bin --save-every 2000000
 *
 * Uso (avaliação no holdout, sem treinar):
 *   ./main_train_eigen --eval-only \
 *       --holdout dados/embeddings/holdout/fase6/holdout.txt \
 *       --vocab dados/embeddings/holdout/fase6/bpe/vocab.json \
 *       --pesos dados/embeddings/output_pesos.json
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <chrono>

#include <unistd.h>

#include <Eigen/Dense>
#include "attention_eigen.hpp"
#include "../embeddings/json.hpp"

using Eigen::MatrixXd;
using Eigen::VectorXd;

using namespace attention_eigen;
using json = nlohmann::json;

// ============================================================================
// T5: normalizacao compativel com nmt_nfkc (NFKC) do sentencepiece
// ============================================================================
// O vocab bpe_v2 foi treinado com normalization_rule_name="nmt_nfkc". O
// tokenizador C++ precisa aplicar a mesma equivalencia antes de tokenizar,
// senao caracteres como 'º', 'ª', '…', '²' e '™' caem em <unk>. Esta rotina
// cobre as equivalencias de compatibilidade relevantes para o corpus:
// ordinais, elipse, super/subscritos, ligaduras, largura total, espacos
// Unicode, fracoes vulgares, numeros circulados/romanos e alguns simbolos.
// Nao altera o vocab.json nem o formato NATC v1.
static void nfkc_append_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

static unsigned nfkc_decode_utf8(const std::string& s, std::size_t& i) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { ++i; return c; }
    std::size_t len = 0;
    unsigned cp = 0;
    if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
    else { ++i; return 0xFFFD; }
    if (i + len > s.size()) { ++i; return 0xFFFD; }
    for (std::size_t k = 1; k < len; ++k) {
        unsigned char cc = static_cast<unsigned char>(s[i + k]);
        if ((cc & 0xC0) != 0x80) { ++i; return 0xFFFD; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    i += len;
    return cp;
}

static const char* nfkc_roman(unsigned cp) {
    static const char* const upper[] = {
        "I", "II", "III", "IV", "V", "VI", "VII", "VIII",
        "IX", "X", "XI", "XII", "L", "C", "D", "M"};
    static const char* const lower[] = {
        "i", "ii", "iii", "iv", "v", "vi", "vii", "viii",
        "ix", "x", "xi", "xii", "l", "c", "d", "m"};
    if (cp >= 0x2160 && cp <= 0x216F) return upper[cp - 0x2160];
    if (cp >= 0x2170 && cp <= 0x217F) return lower[cp - 0x2170];
    return nullptr;
}

static std::string normalizar_nfkc(const std::string& in) {
    std::string out;
    out.reserve(in.size() + in.size() / 4);
    std::size_t i = 0;
    while (i < in.size()) {
        unsigned cp = nfkc_decode_utf8(in, i);
        if (cp < 0x80) { out.push_back(static_cast<char>(cp)); continue; }

        // Espacos Unicode -> espaco ASCII.
        if (cp == 0x00A0 || cp == 0x1680 ||
            (cp >= 0x2000 && cp <= 0x200A) ||
            cp == 0x2028 || cp == 0x2029 ||
            cp == 0x202F || cp == 0x205F || cp == 0x3000) {
            out.push_back(' ');
            continue;
        }
        // Largura total (U+FF01..U+FF5E) -> ASCII.
        if (cp >= 0xFF01 && cp <= 0xFF5E) {
            out.push_back(static_cast<char>(cp - 0xFEE0));
            continue;
        }
        // Subscritos U+2080..U+2089 -> digitos.
        if (cp >= 0x2080 && cp <= 0x2089) {
            out.push_back(static_cast<char>('0' + (cp - 0x2080)));
            continue;
        }
        // Circulados U+2460..U+2473 -> 1..20; U+24EA -> 0.
        if (cp >= 0x2460 && cp <= 0x2473) {
            unsigned n = cp - 0x2460 + 1;
            if (n >= 10) out.push_back(static_cast<char>('0' + n / 10));
            out.push_back(static_cast<char>('0' + n % 10));
            continue;
        }
        if (cp == 0x24EA) { out.push_back('0'); continue; }
        if (const char* r = nfkc_roman(cp)) { out += r; continue; }

        switch (cp) {
            case 0x00AA: out.push_back('a'); break;   // ª
            case 0x00BA: out.push_back('o'); break;   // º
            case 0x00B9: out.push_back('1'); break;   // ¹
            case 0x00B2: out.push_back('2'); break;   // ²
            case 0x00B3: out.push_back('3'); break;   // ³
            case 0x00B5: nfkc_append_utf8(out, 0x03BC); break; // µ -> μ
            case 0x00BC: out.push_back('1'); nfkc_append_utf8(out, 0x2044); out.push_back('4'); break;
            case 0x00BD: out.push_back('1'); nfkc_append_utf8(out, 0x2044); out.push_back('2'); break;
            case 0x00BE: out.push_back('3'); nfkc_append_utf8(out, 0x2044); out.push_back('4'); break;
            case 0x2011: nfkc_append_utf8(out, 0x2010); break; // hifen nao separavel
            case 0x2026: out += "..."; break;  // …
            case 0x2105: out += "c/o"; break;  // ℅
            case 0x2116: out += "No"; break;   // №
            case 0x2120: out += "SM"; break;   // ℠
            case 0x2121: out += "TEL"; break;  // ℡
            case 0x2122: out += "TM"; break;   // ™
            case 0x2126: nfkc_append_utf8(out, 0x03A9); break; // Ω
            case 0x212A: out.push_back('K'); break;            // K
            case 0x212B: nfkc_append_utf8(out, 0x00C5); break; // Å
            case 0xFB00: out += "ff"; break;
            case 0xFB01: out += "fi"; break;
            case 0xFB02: out += "fl"; break;
            case 0xFB03: out += "ffi"; break;
            case 0xFB04: out += "ffl"; break;
            case 0xFB05: out += "st"; break;
            case 0xFB06: out += "st"; break;
            case 0x2070: out.push_back('0'); break;
            case 0x2071: out.push_back('i'); break;
            case 0x2074: out.push_back('4'); break;
            case 0x2075: out.push_back('5'); break;
            case 0x2076: out.push_back('6'); break;
            case 0x2077: out.push_back('7'); break;
            case 0x2078: out.push_back('8'); break;
            case 0x2079: out.push_back('9'); break;
            case 0x207A: out.push_back('+'); break;
            case 0x207B: out.push_back('-'); break;
            case 0x207C: out.push_back('='); break;
            case 0x207D: out.push_back('('); break;
            case 0x207E: out.push_back(')'); break;
            case 0x207F: out.push_back('n'); break;
            case 0x208A: out.push_back('+'); break;
            case 0x208B: out.push_back('-'); break;
            case 0x208C: out.push_back('='); break;
            case 0x208D: out.push_back('('); break;
            case 0x208E: out.push_back(')'); break;
            default: nfkc_append_utf8(out, cp); break;
        }
    }
    return out;
}

// ============================================================================
// Tokenizador BPE simples
// ============================================================================

struct BPETokenizer {
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<int, std::string> id_to_token;
    int vocab_size = 0;
    int unk_id = 0, bos_id = 1, eos_id = 2, pad_id = 3;

    // Marcador de fim de palavra (U+2581) usado como SUFIXO
    // (treat_whitespace_as_suffix=True no sentencepiece).
    static const std::string& word_marker() {
        static const std::string marker = "\xE2\x96\x81";  // ▁
        return marker;
    }

    static bool is_space(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' ||
               c == '\r' || c == '\f' || c == '\v';
    }

    // Comprimento de um caractere UTF-8 a partir do primeiro byte.
    static size_t utf8_char_len(unsigned char c) {
        if (c < 0x80) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;  // byte invalido/continuacao: avanca 1 para nao travar
    }

    bool load(const std::string& path) {
        std::ifstream f(path);
        if (!f) {
            std::cerr << "Erro: nao foi possivel abrir o vocab: " << path << "\n";
            return false;
        }

        json j;
        try {
            f >> j;
        } catch (const std::exception& e) {
            std::cerr << "Erro: JSON invalido em " << path << ": "
                      << e.what() << "\n";
            return false;
        }

        if (!j.is_object()) {
            std::cerr << "Erro: o vocab deve ser um objeto JSON {token: id}, "
                         "mas veio " << j.type_name() << ": " << path << "\n";
            return false;
        }

        vocab.clear();
        id_to_token.clear();
        vocab_size = 0;

        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!it.value().is_number_integer()) {
                std::cerr << "Erro: o id do token '" << it.key()
                          << "' nao e um inteiro em " << path << "\n";
                return false;
            }
            int id = it.value().get<int>();
            vocab[it.key()] = id;
            id_to_token[id] = it.key();
            vocab_size = std::max(vocab_size, id + 1);
        }

        if (vocab.empty()) {
            std::cerr << "Erro: vocab vazio: " << path << "\n";
            return false;
        }
        return true;
    }

    // BPE por ordem de merges: os IDs do vocab.json preservam a ordem de
    // treino do sentencepiece (menor id = merge mais antigo/maior score).
    // Em cada passo, funde o par adjacente cujo resultado tem o menor id.
    // O par so existe se a concatenacao estiver no vocab. O marcador ▁
    // (sufixo) entra como um simbolo e participa dos merges normalmente.
    //
    // ATENCAO: a ordem de merges e INFERIDA dos IDs, nao lida de merges.txt
    // (o merges.txt gerado e apenas a lista de pecas, nao pares de merge).
    // Isso vale para o vocab.json atual, gerado pelo sentencepiece com IDs
    // em ordem de score. Se o vocab for regenerado, revalidar contra
    // sp.encode antes de usar o tokenizador em treino.
    //
    // Normalizacao: este encode NAO aplica nmt_nfkc. Em particular, '²'
    // nao vira '2' e cai em unk; o SentencePiece normaliza '²' -> '2'.
    // Aceito e documentado no README (residuo unico: "O(n²)").
    void encode_word(const std::string& word, std::vector<int>& out) const {
        std::vector<std::string> syms;
        syms.reserve(word.size());
        for (size_t pos = 0; pos < word.size();) {
            size_t clen = utf8_char_len(static_cast<unsigned char>(word[pos]));
            if (clen == 0 || clen > word.size() - pos) clen = 1;
            syms.push_back(word.substr(pos, clen));
            pos += clen;
        }

        while (syms.size() > 1) {
            size_t best_i = syms.size();
            int best_id = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = vocab.find(syms[i] + syms[i + 1]);
                if (it == vocab.end()) continue;
                if (best_i == syms.size() || it->second < best_id) {
                    best_i = i;
                    best_id = it->second;
                }
            }
            if (best_i == syms.size()) break;
            syms[best_i] += syms[best_i + 1];
            syms.erase(syms.begin() + static_cast<long>(best_i) + 1);
        }

        for (const auto& s : syms) {
            auto it = vocab.find(s);
            out.push_back(it != vocab.end() ? it->second : unk_id);
        }
    }

    // T1: geracao nao deve empurrar EOS ao final do prompt. O EOS e um alvo
    // de treino; inclui-lo no prompt faria a previsao partir da posicao errada.
    // T5: normaliza com nmt_nfkc antes de tokenizar (mesmo criterio do BPE).
    std::vector<int> encode(const std::string& texto_bruto,
                            bool adicionar_eos = true) const {
        const std::string text = normalizar_nfkc(texto_bruto);
        std::vector<int> t;
        t.push_back(bos_id);

        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            while (i < n && is_space(static_cast<unsigned char>(text[i]))) ++i;
            if (i >= n) break;

            const size_t start = i;
            while (i < n && !is_space(static_cast<unsigned char>(text[i]))) ++i;

            // Cada palavra recebe o marcador de fim de palavra (sufixo).
            std::string word = text.substr(start, i - start) + word_marker();
            encode_word(word, t);
        }

        if (adicionar_eos) t.push_back(eos_id);
        return t;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string joined;
        for (int id : ids) {
            if (id == bos_id || id == eos_id || id == pad_id || id == unk_id)
                continue;
            auto it = id_to_token.find(id);
            if (it != id_to_token.end()) joined += it->second;
        }

        // ▁ vira espaço.
        const std::string& marker = word_marker();
        std::string spaced;
        spaced.reserve(joined.size() + 8);
        for (size_t i = 0; i < joined.size();) {
            if (joined.compare(i, marker.size(), marker) == 0) {
                spaced += ' ';
                i += marker.size();
            } else {
                spaced += joined[i++];
            }
        }

        // Colapsa espaços repetidos e remove o espaço final.
        std::string out;
        out.reserve(spaced.size());
        bool prev_space = false;
        for (unsigned char c : spaced) {
            if (is_space(c)) {
                if (!prev_space && !out.empty()) out += ' ';
                prev_space = true;
            } else {
                out += static_cast<char>(c);
                prev_space = false;
            }
        }
        while (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    }
};

// ============================================================================
// Math
// ============================================================================

inline float gelu(float x) {
    return 0.5f * x * (1.0f + std::tanh(std::sqrt(2.0f / M_PI) *
             (x + 0.044715f * x * x * x)));
}

inline float gelu_grad(float x) {
    float ta = std::sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x);
    float tv = std::tanh(ta);
    return 0.5f * (1.0f + tv) +
           0.5f * x * (1.0f - tv * tv) * std::sqrt(2.0f / M_PI) *
           (1.0f + 3.0f * 0.044715f * x * x);
}

inline void softmax_row(VectorXd& v) {
    double m = v.maxCoeff();
    VectorXd e = (v.array() - m).exp();
    v = e / e.sum();
}

inline double cross_entropy(const VectorXd& probs, int target) {
    return -std::log(std::max(probs(target), 1e-9));
}

// ============================================================================
// Linear layer (SGD)
// ============================================================================

struct Linear {
    int in_f, out_f;
    MatrixXd W, b;
    MatrixXd dW, db;

    Linear(int in_f_, int out_f_) : in_f(in_f_), out_f(out_f_) {
        std::mt19937 rng(42);
        double scale = std::sqrt(6.0 / (in_f + out_f));
        std::uniform_real_distribution<double> dist(-scale, scale);
        W = MatrixXd::NullaryExpr(out_f, in_f, [&]() { return dist(rng); });
        b = VectorXd::Zero(out_f);
        dW = MatrixXd::Zero(out_f, in_f);
        db = VectorXd::Zero(out_f);
    }

    MatrixXd forward(const MatrixXd& X) const {
        MatrixXd Y = X * W.transpose();
        for (int i = 0; i < X.rows(); ++i)
            Y.row(i) += b.transpose();
        return Y;
    }

    VectorXd forward_vec(const VectorXd& x) const {
        return W * x + b;
    }

    void backward(const MatrixXd& X, const MatrixXd& dY, MatrixXd& dX) {
        dX = dY * W;
        dW += dY.transpose() * X;
        db += dY.colwise().sum().transpose();
    }

    void sgd_step(float lr) {
        W -= lr * dW;
        b -= lr * db;
        dW.setZero();
        db.setZero();
    }
};

// ============================================================================
// LayerNorm
// ============================================================================

struct LayerNorm {
    int dim;
    VectorXd g, beta;
    VectorXd dg, dbeta;
    MatrixXd cached_X;
    VectorXd cached_mean;
    VectorXd cached_inv_std;

    LayerNorm(int d) : dim(d) {
        g = VectorXd::Ones(d);
        beta = VectorXd::Zero(d);
        dg = VectorXd::Zero(d);
        dbeta = VectorXd::Zero(d);
    }

    MatrixXd forward(const MatrixXd& X) {
        cached_X = X;
        int n = X.rows();
        cached_mean = X.rowwise().mean();
        cached_inv_std.resize(n);
        MatrixXd Y(n, dim);
        for (int i = 0; i < n; ++i) {
            VectorXd c = X.row(i).transpose();
            c.array() -= cached_mean(i);
            double var = c.squaredNorm() / dim;
            double is = 1.0 / std::sqrt(var + 1e-5);
            cached_inv_std(i) = is;
            VectorXd c_scaled = c * is;
            Y.row(i) = c_scaled.cwiseProduct(g).transpose() + beta.transpose();
        }
        return Y;
    }

    void backward(const MatrixXd& dY, MatrixXd& dX) {
        int n = dY.rows();
        dX.resize(n, dim);
        // T4: nao zera aqui; o acumulador e zerado uma vez por lote em
        // Model::zero_grad() para permitir acumulacao de gradientes.
        for (int i = 0; i < n; ++i) {
            VectorXd c = cached_X.row(i).transpose();
            c.array() -= cached_mean(i);
            double is = cached_inv_std(i);
            VectorXd xh = c * is;
            // dY.row(i) é row [1,dim]; converte para coluna [dim,1]
            VectorXd dyi = dY.row(i).transpose();
            dg += dyi.cwiseProduct(xh);
            dbeta += dyi;
            VectorXd dy = dyi.cwiseProduct(g);
            double sdy = dy.sum();
            double sdyx = dy.dot(xh);
            VectorXd ones_dim = VectorXd::Ones(dim);
            dX.row(i) = (dy - ones_dim * (sdy / dim) - xh * (sdyx / dim)) * is;
        }
    }

    void sgd_step(float lr) {
        g -= lr * dg;
        beta -= lr * dbeta;
        dg.setZero();
        dbeta.setZero();
    }
};

// ============================================================================
// Bloco Transformer com atenção Eigen
// ============================================================================

struct Block {
    int dim, ff_dim;
    Linear q_proj, k_proj, v_proj, out_proj;
    Linear fc1, fc2;
    LayerNorm ln1, ln2;

    // caches para backward
    MatrixXd cached_X, cached_ln1_out, cached_attn_out, cached_residual1;
    MatrixXd cached_ln2_out, cached_hidden, cached_ff_out;
    Cache attn_cache;

    Block(int d, int ff) : dim(d), ff_dim(ff),
        q_proj(d, d), k_proj(d, d), v_proj(d, d), out_proj(d, d),
        fc1(d, ff), fc2(ff, d), ln1(d), ln2(d) {}

    MatrixXd forward(const MatrixXd& X) {
        cached_X = X;
        MatrixXd ln1o = ln1.forward(X);
        cached_ln1_out = ln1o;
        MatrixXd attn = attention_eigen::forward(ln1o, q_proj.W, k_proj.W, v_proj.W, attn_cache);
        cached_attn_out = attn;
        attn = out_proj.forward(attn);
        MatrixXd res1 = X + attn;
        cached_residual1 = res1;
        MatrixXd ln2o = ln2.forward(res1);
        cached_ln2_out = ln2o;
        MatrixXd hid = fc1.forward(ln2o);
        for (int i = 0; i < hid.rows(); ++i)
            for (int j = 0; j < hid.cols(); ++j)
                hid(i, j) = gelu(hid(i, j));
        cached_hidden = hid;
        MatrixXd ff = fc2.forward(hid);
        cached_ff_out = ff;
        return res1 + ff;
    }

    void backward(const MatrixXd& dOut) {
        int n = dOut.rows();
        // dOut = res1 + ff_out => d_res1 += dOut, d_ff_out = dOut
        MatrixXd d_res1 = dOut;
        MatrixXd d_ff_out = dOut;

        // --- fc2 backward: fc2(hidden) = ff_out [seq, dim] ---
        // d_hidden = d_ff_out * fc2.W  [seq, dim] * [dim, ff_dim] = [seq, ff_dim]
        MatrixXd d_hidden;
        fc2.backward(cached_hidden, d_ff_out, d_hidden);
        // gelu backward (elemento a elemento)
        for (int i = 0; i < d_hidden.rows(); ++i)
            for (int j = 0; j < d_hidden.cols(); ++j)
                d_hidden(i, j) *= gelu_grad(cached_hidden(i, j));

        // --- fc1 backward: fc1(ln2o) = hidden [seq, ff_dim] ---
        // d_ln2o = d_hidden * fc1.W  [seq, ff_dim] * [ff_dim, dim] = [seq, dim]
        MatrixXd d_ln2o;
        fc1.backward(cached_ln2_out, d_hidden, d_ln2o);

        // --- ln2 backward ---
        MatrixXd d_res1b;
        ln2.backward(d_ln2o, d_res1b);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < dim; ++j)
                d_res1(i, j) += d_res1b(i, j);

        // --- attention backward ---
        MatrixXd d_attn = d_res1;
        MatrixXd dWq(dim, dim), dWk(dim, dim), dWv(dim, dim);
        attention_eigen::backward(d_attn, attn_cache, dWq, dWk, dWv);

        // dL/dln1_out = dQ*Wq^T + dK*Wk^T + dV*Wv^T
        MatrixXd dQ, dK, dV;
        attention_eigen::single_head_attention_backward(
            attn_cache.Q, attn_cache.K, attn_cache.V,
            attn_cache.A, d_attn, dQ, dK, dV);
        MatrixXd d_ln1o = dQ * q_proj.W.transpose()
                        + dK * k_proj.W.transpose()
                        + dV * v_proj.W.transpose();

        // acumula gradientes dos pesos de atenção
        q_proj.dW += dWq;
        k_proj.dW += dWk;
        v_proj.dW += dWv;
        // out_proj: dW_out = d_attn^T * attn_out_forward
        MatrixXd attn_out_fwd = attn_cache.A * attn_cache.V;
        MatrixXd dWout = d_attn.transpose() * attn_out_fwd;
        out_proj.dW += dWout;
        out_proj.db += d_attn.colwise().sum().transpose();

        // --- ln1 backward ---
        MatrixXd d_X;
        ln1.backward(d_ln1o, d_X);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < dim; ++j)
                d_X(i, j) += d_res1(i, j);

        grad_X = d_X;
    }

    MatrixXd grad_X;

    void sgd_step(float lr) {
        q_proj.sgd_step(lr);
        k_proj.sgd_step(lr);
        v_proj.sgd_step(lr);
        out_proj.sgd_step(lr);
        fc1.sgd_step(lr);
        fc2.sgd_step(lr);
        ln1.sgd_step(lr);
        ln2.sgd_step(lr);
    }
};

// ============================================================================
// Configuração salva junto dos pesos (config.json)
// ============================================================================

struct ModelConfig {
    int vocab = 0, dim = 0, layers = 0, max_seq = 0;
};

bool load_config(const std::string& caminho, ModelConfig& cfg) {
    std::ifstream f(caminho);
    if (!f) return false;
    try {
        json j;
        f >> j;
        cfg.vocab = j.at("vocab_size").get<int>();
        cfg.dim = j.at("dim").get<int>();
        cfg.layers = j.at("layers").get<int>();
        cfg.max_seq = j.at("max_seq").get<int>();
    } catch (const std::exception& e) {
        std::cerr << "ERRO: config invalido (" << caminho << "): " << e.what() << std::endl;
        return false;
    }
    return cfg.vocab > 0 && cfg.dim > 0 && cfg.layers > 0 && cfg.max_seq > 0;
}

// ============================================================================
// Modelo
// ============================================================================

struct Model {
    int vocab, dim, layers, max_seq;
    MatrixXd emb, pos_emb;
    MatrixXd d_emb, d_pos;
    std::vector<Block> blocks;
    LayerNorm final_ln;
    Linear lm_head;

    Model(int v, int d, int L, int ms)
        : vocab(v), dim(d), layers(L), max_seq(ms),
          final_ln(d), lm_head(d, v) {
        std::mt19937 rng(42);
        std::normal_distribution<double> dist(0.0, 0.02);
        emb = MatrixXd::NullaryExpr(v, d, [&]() { return dist(rng); });
        pos_emb = MatrixXd::NullaryExpr(ms, d, [&]() { return dist(rng); });
        d_emb = MatrixXd::Zero(v, d);
        d_pos = MatrixXd::Zero(ms, d);
        for (int i = 0; i < L; ++i) blocks.emplace_back(d, 1024);
    }

    std::vector<VectorXd> forward_sequence(const std::vector<int>& ids) {
        int s = ids.size();
        MatrixXd X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab) ? 0 : ids[i];
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXd h = X;
        for (auto& blk : blocks) h = blk.forward(h);
        h = final_ln.forward(h);
        MatrixXd logits = lm_head.forward(h);
        std::vector<VectorXd> out;
        for (int i = 0; i < s - 1; ++i) out.push_back(logits.row(i).transpose());
        return out;
    }

    // T1/T2: logits da ultima posicao real (s - 1), usados para prever o
    // proximo token na geracao. Diferente de forward_sequence (que devolve
    // s - 1 linhas para o treino), aqui a ultima posicao nao e descartada,
    // entao um prompt de tamanho 1 (ex.: {BOS}) tambem produz logits validos.
    VectorXd forward_last_logits(const std::vector<int>& ids) {
        int s = (int)ids.size();
        if (s <= 0) return VectorXd();
        MatrixXd X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab) ? 0 : ids[i];
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXd h = X;
        for (auto& blk : blocks) h = blk.forward(h);
        h = final_ln.forward(h);
        MatrixXd logits = lm_head.forward(h);
        return logits.row(s - 1).transpose();
    }

    void backward_sequence(const std::vector<int>& ids,
                           const std::vector<VectorXd>& grad_logits) {
        int s = ids.size();
        MatrixXd X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab) ? 0 : ids[i];
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXd d_h(s, dim);
        d_h.setZero();
        for (int i = 0; i < s - 1; ++i)
            d_h.row(i) += grad_logits[i].transpose() * lm_head.W;
        MatrixXd d_hln;
        final_ln.backward(d_h, d_hln);
        MatrixXd d_prev = d_hln;
        for (int l = layers - 1; l >= 0; --l) {
            blocks[l].backward(d_prev);
            d_prev = blocks[l].grad_X;
        }
        // T4: nao zera d_emb/d_pos aqui; a acumulacao por lote e zerada em
        // Model::zero_grad() antes de cada lote.
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab) ? 0 : ids[i];
            d_emb.row(tok) += d_prev.row(i);
            d_pos.row(i) += d_prev.row(i);
        }
    }

    double compute_loss_and_backward(const std::vector<int>& ids,
                                     double grad_scale = 1.0) {
        int s = ids.size();
        if (s < 2) return 0.0;
        auto logits = forward_sequence(ids);
        double loss = 0.0;
        std::vector<VectorXd> grads(s - 1, VectorXd(vocab));
        for (int i = 0; i < s - 1; ++i) {
            VectorXd lg = logits[i];
            double mx = lg.maxCoeff();
            VectorXd e = (lg.array() - mx).exp();
            double sm = e.sum();
            VectorXd p = e / sm;
            int tgt = (ids[i + 1] < 0 || ids[i + 1] >= vocab) ? 0 : ids[i + 1];
            loss += cross_entropy(p, tgt);
            VectorXd g = p;
            g(tgt) -= 1.0;
            // T4: escala pelo tamanho real do lote antes do backward.
            grads[i] = grad_scale * g;
        }
        backward_sequence(ids, grads);
        return loss / (s - 1);
    }

    // Loss apenas no forward (sem backward), retorna a soma da cross-entropy
    // e o número de tokens previstos (s - 1). Usada na avaliação do holdout.
    double eval_loss(const std::vector<int>& ids, long& ntok) {
        int s = (int)ids.size();
        if (s < 2) { ntok = 0; return 0.0; }
        auto logits = forward_sequence(ids);
        double sum = 0.0;
        for (int i = 0; i < s - 1; ++i) {
            VectorXd lg = logits[i];
            double mx = lg.maxCoeff();
            VectorXd e = (lg.array() - mx).exp();
            VectorXd p = e / e.sum();
            int tgt = (ids[i + 1] < 0 || ids[i + 1] >= vocab) ? 0 : ids[i + 1];
            sum += cross_entropy(p, tgt);
        }
        ntok = s - 1;
        return sum;
    }

    // T4: zera todos os acumuladores de gradiente uma vez por lote. O
    // backward apenas acumula; sgd_step aplica e zera novamente.
    void zero_grad() {
        d_emb.setZero();
        d_pos.setZero();
        lm_head.dW.setZero();
        lm_head.db.setZero();
        final_ln.dg.setZero();
        final_ln.dbeta.setZero();
        for (auto& b : blocks) {
            b.q_proj.dW.setZero();   b.q_proj.db.setZero();
            b.k_proj.dW.setZero();   b.k_proj.db.setZero();
            b.v_proj.dW.setZero();   b.v_proj.db.setZero();
            b.out_proj.dW.setZero(); b.out_proj.db.setZero();
            b.fc1.dW.setZero();      b.fc1.db.setZero();
            b.fc2.dW.setZero();      b.fc2.db.setZero();
            b.ln1.dg.setZero();      b.ln1.dbeta.setZero();
            b.ln2.dg.setZero();      b.ln2.dbeta.setZero();
        }
    }

    void sgd_step(float lr) {
        emb -= lr * d_emb;
        pos_emb -= lr * d_pos;
        d_emb.setZero();
        d_pos.setZero();
        lm_head.sgd_step(lr);
        final_ln.sgd_step(lr);
        for (auto& b : blocks) b.sgd_step(lr);
    }

    std::vector<int> generate(const std::vector<int>& prompt, int max_new,
                              float temp = 0.8f) {
        std::vector<int> gen = prompt;
        std::mt19937 rng(42);
        for (int st = 0; st < max_new; ++st) {
            VectorXd lg = forward_last_logits(gen);
            if (lg.size() == 0) break;
            lg /= temp;
            VectorXd e = (lg.array() - lg.maxCoeff()).exp();
            VectorXd p = e / e.sum();
            std::discrete_distribution<int> dist(p.data(), p.data() + p.size());
            int nx = dist(rng);
            if (nx == 2) break;
            gen.push_back(nx);
        }
        return gen;
    }

    // ========================================================================
    // Salvamento de pesos (state_dict binario) para o chat_cli
    // ========================================================================
    // Serializa o estado NATC v1 no stream informado. Retorna false se
    // qualquer escrita falhar. O chamador e responsavel por flush/fechamento.
    bool serialize_pesos(std::ostream& out) const {
        auto write_mat = [&](const MatrixXd& m) {
            int32_t rows = m.rows(), cols = m.cols();
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
            out.write(reinterpret_cast<const char*>(m.data()), rows * cols * sizeof(double));
        };
        auto write_vec = [&](const VectorXd& v) {
            int32_t n = v.size();
            out.write(reinterpret_cast<const char*>(&n), sizeof(n));      // rows
            int32_t one = 1;
            out.write(reinterpret_cast<const char*>(&one), sizeof(one)); // cols = 1
            out.write(reinterpret_cast<const char*>(v.data()), n * sizeof(double));
        };

        int32_t magic = 0x4E415443; // "NATC"
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        int32_t version = 1;
        out.write(reinterpret_cast<const char*>(&version), sizeof(version));

        int32_t vs = vocab, d = dim, L = layers, ms = max_seq;
        out.write(reinterpret_cast<const char*>(&vs), sizeof(vs));
        out.write(reinterpret_cast<const char*>(&d), sizeof(d));
        out.write(reinterpret_cast<const char*>(&L), sizeof(L));
        out.write(reinterpret_cast<const char*>(&ms), sizeof(ms));

        write_mat(emb);
        write_mat(pos_emb);

        // Final LayerNorm
        write_vec(final_ln.g);
        write_vec(final_ln.beta);

        // LM head
        write_mat(lm_head.W);
        write_vec(lm_head.b);

        // Blocos
        for (int l = 0; l < layers; ++l) {
            const auto& blk = blocks[l];
            int32_t blk_dim = dim, blk_ff = blk.ff_dim;
            out.write(reinterpret_cast<const char*>(&blk_dim), sizeof(blk_dim));
            out.write(reinterpret_cast<const char*>(&blk_ff), sizeof(blk_ff));
            write_mat(blk.q_proj.W); write_vec(blk.q_proj.b);
            write_mat(blk.k_proj.W); write_vec(blk.k_proj.b);
            write_mat(blk.v_proj.W); write_vec(blk.v_proj.b);
            write_mat(blk.out_proj.W); write_vec(blk.out_proj.b);
            write_mat(blk.fc1.W); write_vec(blk.fc1.b);
            write_mat(blk.fc2.W); write_vec(blk.fc2.b);
            write_vec(blk.ln1.g); write_vec(blk.ln1.beta);
            write_vec(blk.ln2.g); write_vec(blk.ln2.beta);
        }

        return out.good();
    }

    std::string config_json_string() const {
        std::ostringstream os;
        os << std::setw(2) << json{
            {"vocab_size", vocab},
            {"dim", dim},
            {"layers", layers},
            {"max_seq", max_seq}
        } << std::endl;
        return os.str();
    }

    bool save_pesos(const std::string& caminho) const {
        std::ofstream out(caminho, std::ios::binary);
        if (!out) {
            std::cerr << "ERRO: nao conseguiu abrir " << caminho << " para escrita." << std::endl;
            return false;
        }

        if (!serialize_pesos(out)) {
            std::cerr << "ERRO: falha ao escrever " << caminho << "." << std::endl;
            return false;
        }

        out.flush();
        if (!out.good()) {
            std::cerr << "ERRO: falha no flush de " << caminho << "." << std::endl;
            return false;
        }
        out.close();
        if (out.fail()) {
            std::cerr << "ERRO: falha ao fechar " << caminho << "." << std::endl;
            return false;
        }
        std::cout << "Pesos salvos (binario) em: " << caminho << std::endl;

        // Salvar config.json para o chat saber as dimensoes antes de ler o binario
        std::string config_path = caminho + ".json";
        std::ofstream cfg(config_path);
        if (!cfg) {
            std::cerr << "ERRO: nao conseguiu abrir " << config_path
                      << " para escrita." << std::endl;
            return false;
        }
        cfg << config_json_string();
        cfg.flush();
        if (!cfg.good()) {
            std::cerr << "ERRO: falha ao escrever " << config_path << "." << std::endl;
            return false;
        }
        cfg.close();
        if (cfg.fail()) {
            std::cerr << "ERRO: falha ao fechar " << config_path << "." << std::endl;
            return false;
        }
        std::cout << "Config salvo em: " << config_path << std::endl;
        return true;
    }

    // Checkpoint periodico: grava .bin e .json em arquivos temporarios no
    // mesmo diretorio e so entao renomeia ambos para os caminhos finais.
    bool save_pesos_atomic(const std::string& caminho) const {
        const std::string pid = std::to_string(static_cast<long long>(::getpid()));
        const std::string config_path = caminho + ".json";
        const std::string tmp_bin = caminho + ".tmp." + pid;
        const std::string tmp_json = config_path + ".tmp." + pid;

        auto remover_tmp = [&]() {
            std::error_code ec;
            std::filesystem::remove(tmp_bin, ec);
            ec.clear();
            std::filesystem::remove(tmp_json, ec);
        };
        auto falhar = [&](const std::string& msg) {
            std::cerr << "ERRO: checkpoint: " << msg << std::endl;
            remover_tmp();
            return false;
        };

        {
            std::ofstream out(tmp_bin, std::ios::binary | std::ios::trunc);
            if (!out) {
                return falhar("nao conseguiu abrir " + tmp_bin + " para escrita");
            }
            if (!serialize_pesos(out)) {
                return falhar("falha ao escrever " + tmp_bin);
            }
            out.flush();
            if (!out.good()) {
                return falhar("falha no flush de " + tmp_bin);
            }
            out.close();
            if (out.fail()) {
                return falhar("falha ao fechar " + tmp_bin);
            }
        }

        {
            std::ofstream cfg(tmp_json, std::ios::trunc);
            if (!cfg) {
                return falhar("nao conseguiu abrir " + tmp_json + " para escrita");
            }
            cfg << config_json_string();
            cfg.flush();
            if (!cfg.good()) {
                return falhar("falha ao escrever " + tmp_json);
            }
            cfg.close();
            if (cfg.fail()) {
                return falhar("falha ao fechar " + tmp_json);
            }
        }

        // Renomeia o binario primeiro e o config depois. Se o segundo rename
        // falhar, o checkpoint final pode existir sozinho, mas as dimensoes do
        // config sao as mesmas em todo checkpoint; nesse caso o erro e fatal.
        std::error_code ec;
        std::filesystem::rename(tmp_bin, caminho, ec);
        if (ec) {
            return falhar("falha ao renomear " + tmp_bin + " -> " + caminho +
                          ": " + ec.message());
        }
        ec.clear();
        std::filesystem::rename(tmp_json, config_path, ec);
        if (ec) {
            return falhar("falha ao renomear " + tmp_json + " -> " + config_path +
                          ": " + ec.message());
        }

        return true;
    }

    // Tamanho exato do estado NATC v1 para esta arquitetura.
    std::uintmax_t expected_pesos_size() const {
        auto mat = [](std::uintmax_t rows, std::uintmax_t cols) {
            return 2 * sizeof(int32_t) + rows * cols * sizeof(double);
        };
        auto vec = [](std::uintmax_t n) {
            return 2 * sizeof(int32_t) + n * sizeof(double);
        };

        // magic, version, vocab, dim, layers e max_seq.
        std::uintmax_t total = 6 * sizeof(int32_t);
        total += mat(vocab, dim) + mat(max_seq, dim);
        total += 2 * vec(dim);             // final_ln.g e final_ln.beta
        total += mat(vocab, dim) + vec(vocab);  // lm_head.W e lm_head.b

        for (const auto& blk : blocks) {
            const auto d = static_cast<std::uintmax_t>(dim);
            const auto ff = static_cast<std::uintmax_t>(blk.ff_dim);
            total += 2 * sizeof(int32_t);  // blk_dim e blk_ff
            total += 4 * (mat(d, d) + vec(d));  // q, k, v e out
            total += mat(ff, d) + vec(ff);      // fc1
            total += mat(d, ff) + vec(d);       // fc2
            total += 4 * vec(d);                // ln1/ln2, g/beta
        }
        return total;
    }

    // ========================================================================
    // Carregamento de pesos (espelha exatamente a ordem de save_pesos)
    // ========================================================================
    bool load_pesos(const std::string& caminho) {
        // 1) Configuração primeiro: informa os tamanhos esperados.
        ModelConfig cfg;
        if (!load_config(caminho + ".json", cfg)) {
            std::cerr << "ERRO: nao conseguiu ler o config " << caminho << ".json"
                      << std::endl;
            return false;
        }
        if (cfg.vocab != vocab || cfg.dim != dim ||
            cfg.layers != layers || cfg.max_seq != max_seq) {
            std::cerr << "ERRO: config (" << cfg.vocab << "/" << cfg.dim << "/"
                      << cfg.layers << "/" << cfg.max_seq
                      << ") nao bate com o modelo (" << vocab << "/" << dim
                      << "/" << layers << "/" << max_seq << ")." << std::endl;
            return false;
        }

        // 2) Antes de ler o binário, valida seu tamanho exato.
        const std::uintmax_t expected_size = expected_pesos_size();
        std::error_code size_ec;
        const std::uintmax_t actual_size = std::filesystem::file_size(caminho, size_ec);
        if (size_ec) {
            std::cerr << "ERRO: nao conseguiu obter o tamanho de " << caminho
                      << ": " << size_ec.message() << std::endl;
            return false;
        }
        if (actual_size != expected_size) {
            std::cerr << "ERRO: tamanho invalido para " << caminho
                      << ": esperado " << expected_size << " bytes, encontrado "
                      << actual_size << " bytes." << std::endl;
            return false;
        }

        // 3) Binário, na mesma ordem em que save_pesos escreveu.
        std::ifstream in(caminho, std::ios::binary);
        if (!in) {
            std::cerr << "ERRO: nao conseguiu abrir " << caminho
                      << " para leitura." << std::endl;
            return false;
        }

        // save_pesos grava tanto matrizes quanto vetores como (rows, cols, dados).
        // O leitor genérico serve para MatrixXd e VectorXd (vetor = n x 1).
        auto read_mat = [&](auto& m) -> bool {
            int32_t rows = 0, cols = 0;
            in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
            in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
            if (!in || rows != m.rows() || cols != m.cols()) return false;
            in.read(reinterpret_cast<char*>(m.data()),
                    (std::streamsize)rows * cols * sizeof(double));
            return (bool)in;
        };

        int32_t magic = 0, version = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&version), sizeof(version));
        if (!in || magic != 0x4E415443 || version != 1) {
            std::cerr << "ERRO: cabecalho binario invalido (magic/version)."
                      << std::endl;
            return false;
        }

        int32_t vs = 0, d = 0, L = 0, ms = 0;
        in.read(reinterpret_cast<char*>(&vs), sizeof(vs));
        in.read(reinterpret_cast<char*>(&d), sizeof(d));
        in.read(reinterpret_cast<char*>(&L), sizeof(L));
        in.read(reinterpret_cast<char*>(&ms), sizeof(ms));
        if (!in || vs != vocab || d != dim || L != layers || ms != max_seq) {
            std::cerr << "ERRO: cabecalho do binario nao bate com o modelo."
                      << std::endl;
            return false;
        }

        if (!read_mat(emb) || !read_mat(pos_emb)) {
            std::cerr << "ERRO: falha ao ler embeddings." << std::endl;
            return false;
        }

        // Final LayerNorm
        if (!read_mat(final_ln.g) || !read_mat(final_ln.beta)) {
            std::cerr << "ERRO: falha ao ler final_ln." << std::endl;
            return false;
        }

        // LM head
        if (!read_mat(lm_head.W) || !read_mat(lm_head.b)) {
            std::cerr << "ERRO: falha ao ler lm_head." << std::endl;
            return false;
        }

        // Blocos
        for (int l = 0; l < layers; ++l) {
            auto& blk = blocks[l];
            int32_t blk_dim = 0, blk_ff = 0;
            in.read(reinterpret_cast<char*>(&blk_dim), sizeof(blk_dim));
            in.read(reinterpret_cast<char*>(&blk_ff), sizeof(blk_ff));
            if (!in || blk_dim != 256 || blk_ff != 1024 ||
                blk_dim != dim || blk_ff != blk.ff_dim) {
                std::cerr << "ERRO: dimensoes do bloco " << l
                          << " nao batem (esperado dim=256/ff=1024; recebido "
                          << blk_dim << "/" << blk_ff << ")." << std::endl;
                return false;
            }
            if (!read_mat(blk.q_proj.W) || !read_mat(blk.q_proj.b) ||
                !read_mat(blk.k_proj.W) || !read_mat(blk.k_proj.b) ||
                !read_mat(blk.v_proj.W) || !read_mat(blk.v_proj.b) ||
                !read_mat(blk.out_proj.W) || !read_mat(blk.out_proj.b) ||
                !read_mat(blk.fc1.W) || !read_mat(blk.fc1.b) ||
                !read_mat(blk.fc2.W) || !read_mat(blk.fc2.b) ||
                !read_mat(blk.ln1.g) || !read_mat(blk.ln1.beta) ||
                !read_mat(blk.ln2.g) || !read_mat(blk.ln2.beta)) {
                std::cerr << "ERRO: falha ao ler pesos do bloco " << l
                          << "." << std::endl;
                return false;
            }
        }

        if (in.peek() != std::char_traits<char>::eof()) {
            std::cerr << "ERRO: bytes residuais ao final de " << caminho
                      << std::endl;
            return false;
        }
        if (in.bad()) {
            std::cerr << "ERRO: falha de leitura ao final de " << caminho
                      << std::endl;
            return false;
        }

        std::cout << "Pesos carregados de: " << caminho << std::endl;
        return true;
    }
};

// ============================================================================
// Data
// ============================================================================

std::vector<std::vector<int>> load_data(const std::string& path,
                                        BPETokenizer& tk, int max_seq) {
    std::vector<std::vector<int>> seqs;
    std::ifstream f(path);
    std::string line;
    int64_t lidos = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto ids = tk.encode(line);
        // T3: se a sequencia excede max_seq e termina em EOS, o resize
        // descartaria o EOS. Preserva-o na ultima posicao (max_seq - 1).
        if ((int)ids.size() > max_seq) {
            const bool terminava_em_eos = !ids.empty() && ids.back() == tk.eos_id;
            ids.resize(max_seq);
            if (terminava_em_eos && max_seq > 0) ids[max_seq - 1] = tk.eos_id;
        }
        if ((int)ids.size() > 2) seqs.push_back(ids);
        lidos++;
        if (lidos % 10000 == 0) {
            std::cout << "[carregando] " << lidos << " sequencias lidas, "
                      << seqs.size() << " validas" << std::endl;
        }
    }
    std::cout << "[carregando] Concluido: " << seqs.size()
              << " sequencias validas de " << lidos << " linhas" << std::endl;
    return seqs;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    std::string treino = "dados/embeddings/treino_final.txt";
    std::string vocab = "dados/embeddings/holdout/fase6/bpe/vocab.json";
    std::string holdout = "dados/embeddings/holdout/fase6/holdout.txt";
    std::string pesos_path = "dados/embeddings/output_pesos.json";
    int epochs = 1, batch = 8, max_seq = 128;
    long max_tokens = 1000000;
    long save_every = 0;
    float lr = 1e-3f;
    bool eval_only = false;
    bool pesos_explicit = false;
    std::string save_pesos_path;
    std::string init_pesos_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--init-pesos" && i + 1 >= argc) {
            std::cerr << "ERRO: --init-pesos exige um caminho de pesos." << std::endl;
            return 2;
        }
        if (a == "--save-every" && i + 1 >= argc) {
            std::cerr << "ERRO: --save-every exige um numero de tokens." << std::endl;
            return 2;
        }
        if (a == "--save-every" && i + 1 < argc) {
            const std::string valor = argv[++i];
            try {
                size_t pos = 0;
                const long long v = std::stoll(valor, &pos);
                if (pos != valor.size() || v < 0 ||
                    v > static_cast<long long>(std::numeric_limits<long>::max())) {
                    std::cerr << "ERRO: --save-every exige um inteiro nao negativo: "
                              << valor << std::endl;
                    return 2;
                }
                save_every = static_cast<long>(v);
            } catch (const std::exception&) {
                std::cerr << "ERRO: --save-every exige um inteiro nao negativo: "
                          << valor << std::endl;
                return 2;
            }
        }
        if (a == "--treino" && i + 1 < argc) treino = argv[++i];
        else if (a == "--vocab" && i + 1 < argc) vocab = argv[++i];
        else if (a == "--holdout" && i + 1 < argc) holdout = argv[++i];
        else if (a == "--pesos" && i + 1 < argc) {
            pesos_path = argv[++i];
            pesos_explicit = true;
        }
        else if (a == "--init-pesos" && i + 1 < argc) init_pesos_path = argv[++i];
        else if (a == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = std::stof(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stol(argv[++i]);
        else if (a == "--save-pesos" && i + 1 < argc) save_pesos_path = argv[++i];
        else if (a == "--eval-only" || a == "--avaliar") eval_only = true;
    }

    if (save_every > 0 && !eval_only && save_pesos_path.empty()) {
        std::cerr << "ERRO: --save-every exige --save-pesos (destino dos "
                     "checkpoints)." << std::endl;
        return 2;
    }
    if (save_every > 0 && eval_only) {
        std::cerr << "AVISO: --save-every ignorado em --eval-only." << std::endl;
    }

    if (!init_pesos_path.empty() && eval_only) {
        std::cerr << "ERRO: --init-pesos nao pode ser combinado com "
                     "--eval-only/--avaliar." << std::endl;
        return 2;
    }
    if (!init_pesos_path.empty() && pesos_explicit) {
        std::cerr << "ERRO: --init-pesos nao pode ser combinado com --pesos."
                  << std::endl;
        return 2;
    }
    if (!init_pesos_path.empty() && !save_pesos_path.empty()) {
        std::error_code init_path_ec, save_path_ec;
        const auto init_abs = std::filesystem::absolute(
            init_pesos_path, init_path_ec).lexically_normal();
        const auto save_abs = std::filesystem::absolute(
            save_pesos_path, save_path_ec).lexically_normal();
        if (init_path_ec || save_path_ec) {
            std::cerr << "ERRO: nao foi possivel normalizar os caminhos de "
                         "--init-pesos/--save-pesos." << std::endl;
            return 2;
        }
        if (init_abs == save_abs) {
            std::cerr << "ERRO: --init-pesos e --save-pesos nao podem apontar "
                         "para o mesmo arquivo: " << init_abs << std::endl;
            return 2;
        }
    }

    BPETokenizer tk;
    if (!tk.load(vocab)) {
        std::cerr << "Erro: não carregou vocab " << vocab << "\n";
        return 1;
    }
    std::cout << "Vocab: " << tk.vocab_size << "\n";

    // ------------------------------------------------------------------
    // Avaliação no holdout (somente forward, sem backward nem sgd_step)
    // ------------------------------------------------------------------
    if (eval_only) {
        ModelConfig cfg;
        if (!load_config(pesos_path + ".json", cfg)) {
            std::cerr << "ERRO: config nao encontrado ou invalido: "
                      << pesos_path << ".json\n";
            return 1;
        }
        std::cout << "Config: vocab=" << cfg.vocab << " dim=" << cfg.dim
                  << " layers=" << cfg.layers << " max_seq=" << cfg.max_seq << "\n";
        if (cfg.vocab != tk.vocab_size) {
            std::cerr << "AVISO: vocab do config (" << cfg.vocab
                      << ") difere do vocab carregado (" << tk.vocab_size
                      << "). Tokens fora do alcance caem no id 0.\n";
        }

        Model model(cfg.vocab, cfg.dim, cfg.layers, cfg.max_seq);
        if (!model.load_pesos(pesos_path)) {
            std::cerr << "ERRO: falha ao carregar os pesos.\n";
            return 1;
        }

        auto hold = load_data(holdout, tk, cfg.max_seq);
        std::cout << "Sequências de holdout: " << hold.size() << "\n";

        double total_loss = 0.0;
        long total_tok = 0;
        double total_seq_loss = 0.0;
        long nseq = 0;
        for (const auto& seq : hold) {
            long n = 0;
            double s = model.eval_loss(seq, n);
            if (n <= 0) continue;
            total_loss += s;
            total_tok += n;
            total_seq_loss += s / (double)n;  // media por token da sequencia
            nseq++;
        }

        double mean_loss = total_tok ? total_loss / (double)total_tok : 0.0;
        double mean_seq_loss = nseq ? total_seq_loss / (double)nseq : 0.0;
        double ppl = std::exp(mean_loss);
        std::cout << std::setprecision(6);
        std::cout << "Eval (somente forward, sem backward):\n"
                  << "  sequencias = " << nseq << "\n"
                  << "  tokens avaliados = " << total_tok << "\n"
                  << "  loss media por token = " << mean_loss << "\n"
                  << "  perplexidade = exp(loss) = " << ppl << "\n"
                  << "  loss media por sequencia (agregacao do print de treino) = "
                  << mean_seq_loss << "\n";
        return 0;
    }

    // ------------------------------------------------------------------
    // Treino
    // ------------------------------------------------------------------
    if (!init_pesos_path.empty()) {
        ModelConfig init_cfg;
        if (!load_config(init_pesos_path + ".json", init_cfg)) {
            std::cerr << "ERRO: --init-pesos: config nao encontrado ou invalido: "
                      << init_pesos_path << ".json" << std::endl;
            return 1;
        }
        if (init_cfg.vocab != tk.vocab_size || init_cfg.dim != 256 ||
            init_cfg.layers != 4 || init_cfg.max_seq != max_seq || max_seq != 128) {
            std::cerr << "ERRO: --init-pesos: config incompativel. Esperado vocab="
                      << tk.vocab_size << "/dim=256/layers=4/max_seq=128; recebido vocab="
                      << init_cfg.vocab << "/dim=" << init_cfg.dim << "/layers="
                      << init_cfg.layers << "/max_seq=" << init_cfg.max_seq
                      << "; max_seq da CLI=" << max_seq << "." << std::endl;
            return 1;
        }
    }

    auto data = load_data(treino, tk, max_seq);
    std::cout << "Sequências: " << data.size() << "\n";

    Model model(tk.vocab_size, 256, 4, 128);
    if (!init_pesos_path.empty() && !model.load_pesos(init_pesos_path)) {
        std::cerr << "ERRO: falha ao carregar os pesos iniciais de "
                  << init_pesos_path << std::endl;
        return 1;
    }
    std::cout << "Modelo: 4L/256d/4h, atenção EIGEN (2D validada)\n";

    const int batch_size = std::max(1, batch);
    long gtok = 0;
    int step = 0;
    long next_save_tok = save_every;
    for (int ep = 1; ep <= epochs && gtok < max_tokens; ++ep) {
        double eloss = 0;
        int cnt = 0;
        int next_print = 100;
        std::mt19937 rng(ep);
        std::shuffle(data.begin(), data.end(), rng);
        auto st = std::chrono::steady_clock::now();
        for (size_t i = 0; i < data.size() && gtok < max_tokens; ) {
            // T4: monta o lote (o ultimo pode ser parcial) respeitando
            // max_tokens, como no loop por sequencia anterior.
            size_t fim = i;
            long gtok_lote = gtok;
            while (fim < data.size() &&
                   static_cast<int>(fim - i) < batch_size &&
                   gtok_lote < max_tokens) {
                gtok_lote += data[fim].size();
                ++fim;
            }
            const int bs = static_cast<int>(fim - i);
            if (bs <= 0) break;

            // Acumula gradientes normalizando pelo tamanho real do lote.
            model.zero_grad();
            const double escala = 1.0 / static_cast<double>(bs);
            double loss_lote = 0.0;
            for (size_t k = i; k < fim; ++k) {
                loss_lote += model.compute_loss_and_backward(data[k], escala);
                gtok += data[k].size();
            }
            eloss += loss_lote;
            cnt += bs;
            model.sgd_step(lr);
            step++;
            i = fim;

            if (cnt >= next_print) {
                std::cout << "  tok=" << gtok << " loss=" << std::setprecision(4)
                          << eloss / cnt << " batch=" << bs << "\n";
                while (next_print <= cnt) next_print += 100;
            }
            if (save_every > 0 && gtok >= next_save_tok) {
                std::cout << "[checkpoint] tok=" << gtok << " salvando em: "
                          << save_pesos_path << "\n";
                if (!model.save_pesos_atomic(save_pesos_path)) {
                    std::cerr << "ERRO: falha no salvamento periodico em tok="
                              << gtok << "; encerrando." << std::endl;
                    return 1;
                }
                std::cout << "[checkpoint] tok=" << gtok << " salvo: "
                          << save_pesos_path << "\n";
                while (next_save_tok <= gtok) {
                    if (next_save_tok > std::numeric_limits<long>::max() - save_every) {
                        next_save_tok = 0;
                        break;
                    }
                    next_save_tok += save_every;
                }
            }
        }
        auto en = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(en - st).count();
        std::cout << "Epoch " << ep << " loss=" << std::setprecision(4)
                  << (cnt ? eloss / cnt : 0.0)
                  << " tok=" << gtok << " " << secs << "s\n";
        if (gtok >= max_tokens) break;

        std::vector<int> prompt = {tk.bos_id};
        auto gen = model.generate(prompt, 30);
        std::cout << "  Sample: " << tk.decode(gen) << "\n";
    }

    std::cout << "\n=== Geração ===\n";
    for (const auto& p : {"Oi Natacha", "Como vai", "O que você acha"}) {
        // T1: prompt de geracao sem EOS forcado ao final.
        auto ids = tk.encode(p, false);
        auto gen = model.generate(ids, 50);
        std::cout << "> " << p << "\n" << tk.decode(gen) << "\n\n";
    }

    if (!save_pesos_path.empty()) {
        if (!model.save_pesos(save_pesos_path)) {
            std::cerr << "ERRO: falha ao salvar os pesos finais em "
                      << save_pesos_path << std::endl;
            return 1;
        }
    }

    return 0;
}
