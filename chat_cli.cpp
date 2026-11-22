/**
 * chat_cli.cpp — Chat terminal da Natacha com Transformer + Atenção Eigen (2D).
 *
 * 100% C++. Carrega pesos salvos por main_train_eigen (--save-pesos)
 * e gera resposta de forma autoregressiva, token por token.
 *
 * Compilação:
 *   g++ -std=c++17 -O3 -I./src/embeddings -I./src/attention_eigen \
 *       -I/usr/include/eigen3 \
 *       chat_cli.cpp src/attention_eigen/attention_eigen.cpp \
 *       -o chat_cli -lpthread
 *
 * Uso:
 *   ./chat_cli
 *
 * Arquivos necessários:
 *   dados/embeddings/output_pesos.json       (pesos binários do Transformer)
 *   dados/embeddings/output_pesos.json.json  (config com dimensoes)
 *   dados/embeddings/holdout/fase6/bpe/vocab.json  (vocab BPE)
 *
 * Comandos:
 *   sair / exit / quit   encerra
 *   ajuda / help         mostra comandos
 *   limpar / clear       zera o contexto
 *   temperatura X        ajusta criatividade (0.3 - 1.5)
 *   debug                liga/desliga detalhes técnicos
 */

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#include <chrono>

#include <Eigen/Dense>
#include "src/embeddings/json.hpp"

using Eigen::MatrixXd;
using Eigen::VectorXd;

using json = nlohmann::json;

// ============================================================================
// Utilitários matemáticos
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

// ============================================================================
// Tokenizador simples (split por espaços, compatível com BPE vocab)
// ============================================================================

class Tokenizer {
public:
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<int, std::string> id_to_token;
    int vocab_size = 0;
    int unk_id = 0, bos_id = 1, eos_id = 2, pad_id = 3;

    bool load_bpe(const std::string& path) {
        std::ifstream f(path);
        if (!f) return false;
        json j;
        f >> j;
        int max_id = 0;
        for (auto& [tok, id] : j.items()) {
            vocab[tok] = id.get<int>();
            id_to_token[id.get<int>()] = tok;
            if (id.get<int>() > max_id) max_id = id.get<int>();
        }
        vocab_size = max_id + 5;
        return true;
    }

    bool load_id_para_palavra(const std::string& path) {
        std::ifstream f(path);
        if (!f) return false;
        json j;
        f >> j;
        auto& arr = j.at("id_para_palavra");
        for (size_t i = 0; i < arr.size(); ++i) {
            std::string palavra = arr[i].get<std::string>();
            vocab[palavra] = static_cast<int>(i);
            id_to_token[static_cast<int>(i)] = palavra;
        }
        vocab_size = static_cast<int>(arr.size()) + 4;
        return true;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        ids.push_back(bos_id);
        std::string palavra;
        for (char c : text) {
            if (std::isspace(static_cast<unsigned char>(c))) {
                if (!palavra.empty()) {
                    auto it = vocab.find(palavra);
                    ids.push_back(it != vocab.end() ? it->second : unk_id);
                    palavra.clear();
                }
            } else {
                palavra += c;
            }
        }
        if (!palavra.empty()) {
            auto it = vocab.find(palavra);
            ids.push_back(it != vocab.end() ? it->second : unk_id);
        }
        ids.push_back(eos_id);
        return ids;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string s;
        for (size_t i = 0; i < ids.size(); ++i) {
            int id = ids[i];
            if (id == bos_id || id == eos_id || id == pad_id) continue;
            auto it = id_to_token.find(id);
            if (it != id_to_token.end()) {
                if (!s.empty()) s += " ";
                s += it->second;
            }
        }
        return s;
    }
};

// ============================================================================
// Camadas do Transformer (mesmas do main_train_eigen)
// ============================================================================

struct Linear {
    int in_f, out_f;
    MatrixXd W;
    VectorXd b;

    Linear() : in_f(0), out_f(0) {}
    Linear(int in_f_, int out_f_) : in_f(in_f_), out_f(out_f_) {
        std::mt19937 rng(42);
        double scale = std::sqrt(6.0 / (in_f + out_f));
        std::uniform_real_distribution<double> dist(-scale, scale);
        W = MatrixXd::NullaryExpr(out_f, in_f, [&]() { return dist(rng); });
        b = VectorXd::Zero(out_f);
    }

    void carregar(std::ifstream& in) {
        int32_t rows, cols;
        in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        in_f = cols;
        out_f = rows;
        W = MatrixXd(rows, cols);
        in.read(reinterpret_cast<char*>(W.data()), rows * cols * sizeof(double));
        in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        b = VectorXd(rows);
        in.read(reinterpret_cast<char*>(b.data()), rows * sizeof(double));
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
};

struct LayerNorm {
    int dim;
    VectorXd g, beta;

    LayerNorm() : dim(0) {}
    LayerNorm(int d) : dim(d) {
        g = VectorXd::Ones(d);
        beta = VectorXd::Zero(d);
    }

    void carregar(std::ifstream& in) {
        int32_t rows, cols;
        in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        dim = rows;
        g = VectorXd(rows);
        in.read(reinterpret_cast<char*>(g.data()), rows * sizeof(double));
        in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        beta = VectorXd(rows);
        in.read(reinterpret_cast<char*>(beta.data()), rows * sizeof(double));
    }

    MatrixXd forward(const MatrixXd& X) const {
        int n = X.rows();
        VectorXd mean = X.rowwise().mean();
        MatrixXd Y(n, dim);
        for (int i = 0; i < n; ++i) {
            VectorXd c = X.row(i).transpose();
            c.array() -= mean(i);
            double var = c.squaredNorm() / dim;
            double is = 1.0 / std::sqrt(var + 1e-5);
            Y.row(i) = (c * is).cwiseProduct(g).transpose() + beta.transpose();
        }
        return Y;
    }

    VectorXd forward_vec(const VectorXd& x) const {
        double mean = x.mean();
        VectorXd c = x;
        c.array() -= mean;
        double var = c.squaredNorm() / dim;
        double is = 1.0 / std::sqrt(var + 1e-5);
        return (c * is).cwiseProduct(g) + beta;
    }
};

// Atenção causal single-head (mesma lógica do attention_eigen.cpp)
struct AttentionEigen {
    int dim;
    Linear q_proj, k_proj, v_proj, out_proj;

    AttentionEigen() : dim(0), q_proj(0, 0), k_proj(0, 0), v_proj(0, 0), out_proj(0, 0) {}
    AttentionEigen(int d) : dim(d), q_proj(d, d), k_proj(d, d), v_proj(d, d), out_proj(d, d) {}

    void carregar(std::ifstream& in) {
        // dim já está definido pelo Block; não há cabeçalho separado no binário
        q_proj.carregar(in);
        k_proj.carregar(in);
        v_proj.carregar(in);
        out_proj.carregar(in);
    }

    MatrixXd forward(const MatrixXd& X) const {
        MatrixXd Q = q_proj.forward(X);
        MatrixXd K = k_proj.forward(X);
        MatrixXd V = v_proj.forward(X);

        MatrixXd scores = (Q * K.transpose()) / std::sqrt(static_cast<double>(dim));

        // Máscara causal
        int seq = scores.rows();
        for (int i = 0; i < seq; ++i)
            for (int j = i + 1; j < seq; ++j)
                scores(i, j) = -1e9;

        // Softmax row-wise
        MatrixXd A(seq, seq);
        for (int i = 0; i < seq; ++i) {
            VectorXd row = scores.row(i).transpose();
            softmax_row(row);
            A.row(i) = row.transpose();
        }

        MatrixXd attn_out = A * V;
        return out_proj.forward(attn_out);
    }
};

struct Block {
    int dim, ff_dim;
    AttentionEigen attn;
    Linear fc1, fc2;
    LayerNorm ln1, ln2;

    Block() : dim(0), ff_dim(0) {}
    Block(int d, int ff) : dim(d), ff_dim(ff),
        attn(d), fc1(d, ff), fc2(ff, d), ln1(d), ln2(d) {}

    void carregar(std::ifstream& in) {
        int32_t d, ff;
        in.read(reinterpret_cast<char*>(&d), sizeof(d));
        in.read(reinterpret_cast<char*>(&ff), sizeof(ff));
        dim = d;
        ff_dim = ff;
        attn.dim = dim;
        attn.carregar(in);
        fc1.carregar(in);
        fc2.carregar(in);
        ln1.carregar(in);
        ln2.carregar(in);
    }

    MatrixXd forward(const MatrixXd& X) const {
        // LN1 -> Attention -> Residual
        MatrixXd ln1o = ln1.forward(X);
        MatrixXd attn_out = attn.forward(ln1o);
        MatrixXd res1 = X + attn_out;

        // LN2 -> FF -> Residual
        MatrixXd ln2o = ln2.forward(res1);
        MatrixXd hid = fc1.forward(ln2o);
        for (int i = 0; i < hid.rows(); ++i)
            for (int j = 0; j < hid.cols(); ++j)
                hid(i, j) = gelu(hid(i, j));
        MatrixXd ff_out = fc2.forward(hid);
        return res1 + ff_out;
    }
};

// ============================================================================
// Modelo completo
// ============================================================================

struct TransformerModel {
    int vocab_size, dim, layers, max_seq;
    MatrixXd emb, pos_emb;
    std::vector<Block> blocks;
    LayerNorm final_ln;
    Linear lm_head;

    TransformerModel() : vocab_size(0), dim(0), layers(0), max_seq(0) {}

    bool carregar(const std::string& caminho) {
        std::ifstream in(caminho, std::ios::binary);
        if (!in) return false;

        int32_t magic, version;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&version), sizeof(version));
        if (magic != 0x4E415443) {  // "NATC"
            std::cerr << "ERRO: arquivo de pesos nao eh um estado valido da Natacha." << std::endl;
            return false;
        }

        int32_t vs, d, L, ms;
        in.read(reinterpret_cast<char*>(&vs), sizeof(vs));
        in.read(reinterpret_cast<char*>(&d), sizeof(d));
        in.read(reinterpret_cast<char*>(&L), sizeof(L));
        in.read(reinterpret_cast<char*>(&ms), sizeof(ms));

        vocab_size = vs;
        dim = d;
        layers = L;
        max_seq = ms;

        // Embeddings
        emb = MatrixXd(vocab_size, dim);
        {
            int32_t rows, cols;
            in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
            in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
            in.read(reinterpret_cast<char*>(emb.data()), vocab_size * dim * sizeof(double));
        }

        pos_emb = MatrixXd(max_seq, dim);
        {
            int32_t rows, cols;
            in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
            in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
            in.read(reinterpret_cast<char*>(pos_emb.data()), max_seq * dim * sizeof(double));
        }

        // Final LayerNorm
        final_ln.carregar(in);

        // LM head
        lm_head.carregar(in);

        // Blocos
        blocks.resize(layers);
        for (int l = 0; l < layers; ++l)
            blocks[l].carregar(in);

        in.close();
        return true;
    }

    // Forward de uma sequência. Retorna logits para cada posição [seq-1, vocab]
    std::vector<VectorXd> forward_sequence(const std::vector<int>& ids) const {
        int s = ids.size();
        MatrixXd X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab_size) ? 0 : ids[i];
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXd h = X;
        for (const auto& blk : blocks) h = blk.forward(h);
        h = final_ln.forward(h);
        MatrixXd logits = lm_head.forward(h);
        std::vector<VectorXd> out;
        for (int i = 0; i < s - 1; ++i) out.push_back(logits.row(i).transpose());
        return out;
    }

    // Geração autoregressiva
    std::vector<int> generate(const std::vector<int>& prompt, int max_new,
                              float temp = 0.8f, int seed = 42) const {
        std::vector<int> gen = prompt;
        std::mt19937 rng(seed);
        for (int st = 0; st < max_new; ++st) {
            auto rows = forward_sequence(gen);
            if (rows.empty()) break;
            VectorXd lg = rows.back();
            lg /= temp;
            lg = lg.array() - lg.maxCoeff();
            VectorXd e = lg.array().exp();
            VectorXd p = e / e.sum();
            std::discrete_distribution<int> dist(p.data(), p.data() + p.size());
            int nx = dist(rng);
            if (nx == 2) break; // EOS
            gen.push_back(nx);
        }
        return gen;
    }
};

// ============================================================================
// Chat
// ============================================================================

int main() {
    std::cout << "==============================================" << std::endl;
    std::cout << "===      NATACHA TERMINAL CHAT            ===" << std::endl;
    std::cout << "===      Transformer + Atencao Eigen 2D   ===" << std::endl;
    std::cout << "===      100% C++ - sem Python            ===" << std::endl;
    std::cout << "==============================================" << std::endl;
    std::cout << std::endl;

    // 1. Carrega config (dimensoes do modelo salvo)
    std::vector<std::string> config_caminhos = {
        "dados/embeddings/output_pesos.json.json",
        "../dados/embeddings/output_pesos.json.json"
    };
    std::string config_path;
    for (const auto& c : config_caminhos) {
        std::ifstream teste(c);
        if (teste.good()) { config_path = c; break; }
    }
    if (config_path.empty()) {
        std::cerr << "ERRO: config.json nao encontrado." << std::endl;
        std::cerr << "Rode o treino com --save-pesos dados/embeddings/output_pesos.json primeiro." << std::endl;
        return 1;
    }
    json cfg;
    {
        std::ifstream cf(config_path);
        cf >> cfg;
    }
    int32_t cfg_vocab = cfg["vocab_size"].get<int32_t>();
    int32_t cfg_dim = cfg["dim"].get<int32_t>();
    int32_t cfg_layers = cfg["layers"].get<int32_t>();
    int32_t cfg_max_seq = cfg["max_seq"].get<int32_t>();
    std::cout << "Config: vocab=" << cfg_vocab << " dim=" << cfg_dim
              << " layers=" << cfg_layers << " max_seq=" << cfg_max_seq << std::endl;

    // 2. Carrega tokenizer
    Tokenizer tokenizer;
    std::vector<std::string> vocab_caminhos = {
        "dados/embeddings/holdout/fase6/bpe/vocab.json",
        "../dados/embeddings/holdout/fase6/bpe/vocab.json",
        "dados/embeddings/vocab_local.json",
        "../dados/embeddings/vocab_local.json"
    };
    std::string vocab_path;
    for (const auto& c : vocab_caminhos) {
        std::ifstream teste(c);
        if (teste.good()) { vocab_path = c; break; }
    }
    if (vocab_path.empty()) {
        std::cerr << "ERRO: vocab nao encontrado." << std::endl;
        return 1;
    }
    std::ifstream vf(vocab_path);
    json vj;
    vf >> vj;
    if (vj.contains("id_para_palavra")) {
        auto& arr = vj.at("id_para_palavra");
        for (size_t i = 0; i < arr.size(); ++i) {
            std::string palavra = arr[i].get<std::string>();
            tokenizer.vocab[palavra] = static_cast<int>(i);
            tokenizer.id_to_token[static_cast<int>(i)] = palavra;
        }
        tokenizer.vocab_size = static_cast<int>(arr.size()) + 4;
    } else {
        int max_id = 0;
        for (auto& [tok, id] : vj.items()) {
            tokenizer.vocab[tok] = id.get<int>();
            tokenizer.id_to_token[id.get<int>()] = tok;
            if (id.get<int>() > max_id) max_id = id.get<int>();
        }
        tokenizer.vocab_size = max_id + 5;
    }
    // Ajusta vocab_size para bater com o modelo salvo
    tokenizer.vocab_size = cfg_vocab;
    std::cout << "Vocabulario: " << tokenizer.vocab_size << " tokens (de " << vocab_path << ")" << std::endl;

    // 3. Carrega pesos do Transformer (binario)
    TransformerModel modelo;
    modelo.vocab_size = cfg_vocab;
    modelo.dim = cfg_dim;
    modelo.layers = cfg_layers;
    modelo.max_seq = cfg_max_seq;

    std::vector<std::string> pesos_caminhos = {
        "dados/embeddings/output_pesos.json",
        "../dados/embeddings/output_pesos.json"
    };
    std::string pesos_path;
    for (const auto& c : pesos_caminhos) {
        std::ifstream teste(c);
        if (teste.good()) { pesos_path = c; break; }
    }
    if (pesos_path.empty()) {
        std::cerr << "ERRO: output_pesos.json nao encontrado." << std::endl;
        std::cerr << "Rode o treino com --save-pesos dados/embeddings/output_pesos.json primeiro." << std::endl;
        return 1;
    }
    if (!modelo.carregar(pesos_path)) {
        std::cerr << "ERRO: falha ao carregar pesos " << pesos_path << std::endl;
        return 1;
    }
    std::cout << "Pesos carregados: " << pesos_path << std::endl;
    std::cout << "Modelo: " << modelo.layers << "L/" << modelo.dim << "d/" << modelo.max_seq << "seq" << std::endl;
    std::cout << std::endl;

    // Estado do chat
    std::vector<std::string> historico;
    const size_t max_historico = 24;
    int max_tokens = 40;
    float temperatura = 0.8f;
    bool debug = false;

    std::cout << "=== Chat iniciado. Digite 'sair' para encerrar. ===" << std::endl << std::endl;

    std::string entrada;
    while (true) {
        std::cout << "Voce: ";
        if (!std::getline(std::cin, entrada)) break;

        // Trim
        size_t ini = entrada.find_first_not_of(" \t\r\n");
        if (ini == std::string::npos) entrada.clear();
        else entrada = entrada.substr(ini, entrada.find_last_not_of(" \t\r\n") - ini + 1);

        if (entrada == "sair" || entrada == "exit" || entrada == "quit") {
            std::cout << "Natacha: Ate mais! Vou ficar de olho no Felix." << std::endl;
            break;
        }
        if (entrada == "ajuda" || entrada == "help") {
            std::cout << "Comandos:" << std::endl;
            std::cout << "  sair         - encerra o chat" << std::endl;
            std::cout << "  limpar       - zera o contexto" << std::endl;
            std::cout << "  temperatura X- ajusta criatividade (0.3 a 1.5)" << std::endl;
            std::cout << "  debug        - liga/desliga detalhes tecnicos" << std::endl;
            std::cout << "  ajuda        - esta mensagem" << std::endl;
            continue;
        }
        if (entrada == "limpar" || entrada == "clear") {
            historico.clear();
            std::cout << "Natacha: Contexto limpo." << std::endl;
            continue;
        }
        if (entrada == "debug") {
            debug = !debug;
            std::cout << "Natacha: debug " << (debug ? "ligado" : "desligado") << "." << std::endl;
            continue;
        }
        if (entrada.rfind("temperatura", 0) == 0) {
            try {
                float t = std::stof(entrada.substr(11));
                if (t > 0.0f && t <= 2.0f) {
                    temperatura = t;
                    std::cout << "Natacha: temperatura ajustada para " << temperatura << std::endl;
                } else {
                    std::cout << "Natacha: temperatura deve estar entre 0.1 e 2.0" << std::endl;
                }
            } catch (...) {
                std::cout << "Natacha: formato invalido. Use: temperatura 0.8" << std::endl;
            }
            continue;
        }
        if (entrada.empty()) {
            std::cout << "Natacha: ..." << std::endl;
            continue;
        }

        // Contexto = historico + mensagem atual
        std::vector<std::string> contexto = historico;
        std::string palavra;
        for (char c : entrada) {
            if (std::isspace(static_cast<unsigned char>(c))) {
                if (!palavra.empty()) { contexto.push_back(palavra); palavra.clear(); }
            } else {
                palavra += c;
            }
        }
        if (!palavra.empty()) contexto.push_back(palavra);

        auto t0 = std::chrono::steady_clock::now();

        // Codifica contexto
        std::vector<int> ids;
        for (const auto& p : contexto) {
            auto it = tokenizer.vocab.find(p);
            ids.push_back(it != tokenizer.vocab.end() ? it->second : tokenizer.unk_id);
        }

        // Gera resposta
        auto gen = modelo.generate(ids, max_tokens, temperatura);

        // Extrai apenas as palavras geradas (após os ids do contexto)
        std::string resposta_gerada;
        {
            std::string out;
            for (size_t i = ids.size(); i < gen.size(); ++i) {
                int id = gen[i];
                if (id == tokenizer.bos_id || id == tokenizer.eos_id || id == tokenizer.pad_id) continue;
                auto it = tokenizer.id_to_token.find(id);
                if (it != tokenizer.id_to_token.end()) {
                    if (!out.empty()) out += " ";
                    out += it->second;
                }
            }
            resposta_gerada = out;
        }

        if (resposta_gerada.empty()) {
            resposta_gerada = "Ainda nao aprendi nada sobre isso.";
        }

        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();

        std::cout << "Natacha: " << resposta_gerada << std::endl;
        if (debug) std::cout << "   [debug] tempo: " << dt << " ms | temp=" << temperatura << std::endl;
        std::cout << std::endl;

        // Atualiza histórico com as palavras da entrada
        for (const auto& p : contexto) {
            if (historico.size() >= max_historico) break;
            historico.push_back(p);
        }
        if (historico.size() > max_historico) {
            historico.erase(historico.begin(),
                            historico.begin() + (historico.size() - max_historico));
        }
    }

    std::cout << std::endl << "=== Chat encerrado. ===" << std::endl;
    return 0;
}
