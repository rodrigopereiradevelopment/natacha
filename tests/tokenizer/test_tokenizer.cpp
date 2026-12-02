// tests/tokenizer/test_tokenizer.cpp
//
// Testes do tokenizador BPE (struct BPETokenizer) usado por
// src/embeddings/main_train_eigen.cpp.
//
// A struct abaixo é uma cópia de referência da implementação de produção.
// Ela é standalone de propósito: o comando de compilação da tarefa compila
// apenas este arquivo (sem src/attention_eigen/attention_eigen.cpp), então
// não é possível incluir main_train_eigen.cpp inteiro (ele referencia a
// atenção e exigiria link adicional).

#include "json.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

// ============================================================================
// Cópia de referência da struct BPETokenizer (main_train_eigen.cpp)
// ============================================================================

struct BPETokenizer {
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<int, std::string> id_to_token;
    int vocab_size = 0;
    int unk_id = 0, bos_id = 1, eos_id = 2, pad_id = 3;

    static const std::string& word_marker() {
        static const std::string marker = "\xE2\x96\x81";  // ▁
        return marker;
    }

    static bool is_space(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' ||
               c == '\r' || c == '\f' || c == '\v';
    }

    static size_t utf8_char_len(unsigned char c) {
        if (c < 0x80) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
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

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> t;
        t.push_back(bos_id);

        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            while (i < n && is_space(static_cast<unsigned char>(text[i]))) ++i;
            if (i >= n) break;

            const size_t start = i;
            while (i < n && !is_space(static_cast<unsigned char>(text[i]))) ++i;

            std::string word = text.substr(start, i - start) + word_marker();
            encode_word(word, t);
        }

        t.push_back(eos_id);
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
// Utilitários de teste
// ============================================================================

static int falhas = 0;

static void check(bool cond, const std::string& msg) {
    if (cond) {
        std::cout << "[OK]   " << msg << "\n";
    } else {
        std::cout << "[FAIL] " << msg << "\n";
        falhas++;
    }
}

static std::string normalize_ws(const std::string& s) {
    std::string out;
    bool prev_space = false;
    for (unsigned char c : s) {
        if (BPETokenizer::is_space(c)) {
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

static std::string json_escape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

static bool dir_writable(const std::string& dir) {
    std::string probe = dir + "/.natacha_probe";
    std::ofstream f(probe);
    if (!f) return false;
    f.close();
    std::remove(probe.c_str());
    return true;
}

static std::string temp_path(const std::string& name) {
    if (dir_writable("/tmp/opencode")) return "/tmp/opencode/" + name;
    return "/tmp/" + name;
}

static void write_file(const std::string& path, const std::string& content) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Erro: nao consegui escrever " << path << "\n";
        std::exit(1);
    }
    f << content;
}

static std::vector<std::string> utf8_codepoints(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        size_t len = BPETokenizer::utf8_char_len(static_cast<unsigned char>(s[i]));
        if (len == 0 || i + len > s.size()) len = 1;
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

// ============================================================================
// Testes
// ============================================================================

int main() {
    const std::vector<std::string> frases = {
        "A Natacha gosta de música clássica.",
        "Você já leu o livro sobre coração e pulmão?",
        "O pão de queijo é delicioso, não é?",
        "Ele disse: — Vamos ao parque amanhã!",
        "A ação do filme foi emocionante; chorei muito.",
        "Órgão, avô e linguiça: três palavras com acento.",
        "O quilômetro é uma unidade de distância.",
        "Ela comprou café, leite e açúcar no mercado.",
        "Não sei se é possível, mas vamos tentar.",
        "A música começou às oito horas (pontualmente).",
    };

    const std::vector<std::string> palavras_comuns = {
        "coração", "ação", "não", "música", "você",
        "pão", "avô", "linguiça", "quilômetro", "órgão",
    };

    // ------------------------------------------------------------------
    // Vocab pequeno de exemplo: especiais + todos os caracteres usados
    // + algumas peças multi-caractere e seus merges intermediários para
    // exercitar a ordem de merges (menor id = merge mais antigo).
    // ------------------------------------------------------------------
    std::set<std::string> tokens;
    for (const auto& s : frases)
        for (const auto& cp : utf8_codepoints(s))
            if (!BPETokenizer::is_space(static_cast<unsigned char>(cp[0])))
                tokens.insert(cp);
    for (const auto& w : palavras_comuns)
        for (const auto& cp : utf8_codepoints(w))
            tokens.insert(cp);
    tokens.insert(BPETokenizer::word_marker());

    for (const auto& piece : {
             "go", "gos", "gost", "gosto",
             "que▁", "de▁", "não▁", "gosto▁", "música▁", "coração▁",
             "você▁", "ação▁", "pão▁", "avô▁", "linguiça▁",
             "quilômetro▁", "órgão▁", "está▁", "é▁",
             ".▁", ",▁", "!▁", "?▁", ";▁", ":▁"})
        tokens.insert(piece);

    std::ostringstream js;
    js << "{\n";
    js << "  \"<unk>\": 0,\n";
    js << "  \"<s>\": 1,\n";
    js << "  \"</s>\": 2,\n";
    js << "  \"<pad>\": 3";
    int next_id = 4;
    for (const auto& tok : tokens) {
        js << ",\n  \"" << json_escape(tok) << "\": " << next_id++;
    }
    js << "\n}\n";

    const std::string vocab_path = temp_path("natacha_test_vocab.json");
    write_file(vocab_path, js.str());

    BPETokenizer tk;
    std::cout << "=== Teste de load (vocab de exemplo) ===\n";
    check(tk.load(vocab_path), "load do vocab de exemplo");
    check(tk.vocab_size > 4, "vocab_size calculado (" + std::to_string(tk.vocab_size) + ")");
    check(tk.unk_id == 0 && tk.bos_id == 1 && tk.eos_id == 2 && tk.pad_id == 3,
          "ids especiais 0/1/2/3 preservados");
    std::cout << "\n";

    // ------------------------------------------------------------------
    // 1. Round-trip em 10 frases em português com acento e pontuação.
    // ------------------------------------------------------------------
    std::cout << "=== Teste 1: round-trip (10 frases) ===\n";
    for (size_t k = 0; k < frases.size(); ++k) {
        const std::string norm = normalize_ws(frases[k]);
        const auto ids = tk.encode(norm);
        const std::string volta = tk.decode(ids);

        std::cout << "Frase " << (k + 1) << ": \"" << norm << "\"\n";
        std::cout << "  ids:";
        for (int id : ids) std::cout << " " << id;
        std::cout << "\n  decode: \"" << volta << "\"\n";

        check(volta == norm, "round-trip frase " + std::to_string(k + 1));
    }
    std::cout << "\n";

    // ------------------------------------------------------------------
    // 2. Nenhuma palavra comum vira unk quando todos os caracteres
    //    estão no vocab.
    // ------------------------------------------------------------------
    std::cout << "=== Teste 2: palavras comuns sem unk_id ===\n";
    for (const auto& w : palavras_comuns) {
        const auto ids = tk.encode(w);
        const bool tem_unk =
            std::find(ids.begin(), ids.end(), tk.unk_id) != ids.end();
        check(!tem_unk, "sem unk: \"" + w + "\"");
    }

    // A ordem de merges deve produzir a peça inteira "gosto▁".
    {
        const auto ids = tk.encode("gosto");
        const bool usou_peca_inteira =
            ids.size() == 3 && ids[1] == tk.vocab.at("gosto▁");
        check(usou_peca_inteira, "ordem de merges produz a peça inteira gosto▁");
    }
    std::cout << "\n";

    // ------------------------------------------------------------------
    // 3. Load de vocab com escapes (\" , \\ , \u00e9 , \n).
    // ------------------------------------------------------------------
    std::cout << "=== Teste 3: escapes no vocab ===\n";
    const std::string esc_path = temp_path("natacha_test_vocab_escapes.json");
    write_file(esc_path, R"JSON({
  "<unk>": 0,
  "<s>": 1,
  "</s>": 2,
  "<pad>": 3,
  "caf\u00e9": 4,
  "a\"b": 5,
  "c\\d": 6,
  "linha\nquebrada": 7
})JSON");

    BPETokenizer esc;
    check(esc.load(esc_path), "load do vocab com escapes");
    check(esc.vocab.count("café") == 1 && esc.vocab["café"] == 4,
          "escape \\u00e9 decodifica para café");
    check(esc.vocab.count("a\"b") == 1 && esc.vocab["a\"b"] == 5,
          "escape \\\" decodifica para aspas");
    check(esc.vocab.count("c\\d") == 1 && esc.vocab["c\\d"] == 6,
          "escape \\\\ decodifica para barra invertida");
    check(esc.vocab.count("linha\nquebrada") == 1 &&
              esc.vocab["linha\nquebrada"] == 7,
          "escape \\n decodifica para newline");
    check(esc.id_to_token.count(4) == 1 && esc.id_to_token.at(4) == "café",
          "id_to_token reverso do escape");
    std::cout << "\n";

    // ------------------------------------------------------------------
    // 4. Load rejeita formatos inválidos (mensagens de erro esperadas).
    // ------------------------------------------------------------------
    std::cout << "=== Teste 4: rejeição de vocab inválido ===\n";
    std::cout << "(as mensagens de erro abaixo são esperadas)\n";

    const std::string array_path = temp_path("natacha_test_vocab_array.json");
    write_file(array_path, "[1, 2, 3]\n");
    BPETokenizer array_tk;
    check(!array_tk.load(array_path), "rejeita JSON que não é objeto");

    const std::string nonint_path = temp_path("natacha_test_vocab_nonint.json");
    write_file(nonint_path, "{\"a\": \"x\"}\n");
    BPETokenizer nonint_tk;
    check(!nonint_tk.load(nonint_path), "rejeita id que não é inteiro");

    BPETokenizer missing_tk;
    check(!missing_tk.load(temp_path("natacha_test_vocab_inexistente.json")),
          "rejeita arquivo inexistente");
    std::cout << "\n";

    // ------------------------------------------------------------------
    // Limpeza dos arquivos temporários.
    // ------------------------------------------------------------------
    std::remove(vocab_path.c_str());
    std::remove(esc_path.c_str());
    std::remove(array_path.c_str());
    std::remove(nonint_path.c_str());

    std::cout << "============================================================\n";
    if (falhas == 0) {
        std::cout << "RESULTADO: TODOS OS TESTES PASSARAM\n";
        return 0;
    }
    std::cout << "RESULTADO: " << falhas << " TESTE(S) FALHARAM\n";
    return 1;
}
