/**
 * chat_cli.cpp — Chat terminal da Natacha com Transformer + Atenção Eigen.
 *
 * 100% C++. Carrega diretamente o estado binário NATC v1 salvo por
 * main_train_eigen (--save-pesos), sem depender de um config .json externo.
 *
 * Compilação direta:
 *   g++ -std=c++17 -O3 -I. -I./src/embeddings -I/usr/include/eigen3 \
 *       chat_cli.cpp -o chat_cli -lpthread
 *
 * Uso:
 *   ./chat_cli [--pesos ARQUIVO.bin] [--vocab vocab.json]
 *              [--max-tokens N] [--temp T] [--top-k K] [--seed S]
 *
 * Comandos no terminal:
 *   sair / exit / quit       encerra
 *   ajuda / help             mostra os comandos
 *   limpar / clear           zera o contexto
 *   temperatura [X]          mostra/ajusta a temperatura (0.1 a 2.0)
 *   debug                    liga/desliga detalhes técnicos
 */

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <signal.h>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#include <Eigen/Dense>
#include "src/embeddings/json.hpp"

using Eigen::MatrixXd;
using Eigen::VectorXd;
using json = nlohmann::json;
namespace fs = std::filesystem;

// ============================================================================
// Constantes e estado global
// ============================================================================

namespace {

constexpr double PI = 3.14159265358979323846;

constexpr int DEFAULT_MAX_TOKENS = 40;
constexpr float DEFAULT_TEMPERATURA = 0.8f;
constexpr int DEFAULT_TOP_K = 40;
constexpr std::uint32_t DEFAULT_SEED = 42;
constexpr std::size_t MAX_ENTRADA = 2048;          // bytes por linha (UTF-8)
constexpr std::size_t MAX_HISTORICO_TOKENS = 4096; // teto de memória do contexto

constexpr int MAX_VOCAB = 1000000;
constexpr int MAX_DIM = 4096;
constexpr int MAX_LAYERS = 128;
constexpr int MAX_SEQ = 4096;
constexpr int MAX_FF = 65536;

constexpr int32_t NATC_MAGIC = 0x4E415443;  // "NATC"
constexpr int32_t NATC_VERSION = 1;

volatile std::sig_atomic_t g_interrompido = 0;

void ao_interromper(int) {
    g_interrompido = 1;
}

bool saida_eh_terminal() {
#if defined(_WIN32)
    return _isatty(_fileno(stdout)) != 0;
#else
    return isatty(STDOUT_FILENO) != 0;
#endif
}

bool usar_cor() {
    const char* no_color = std::getenv("NO_COLOR");
    return no_color == nullptr && saida_eh_terminal();
}

bool g_cor = false;

std::string cor(const char* codigo) {
    return g_cor ? std::string(codigo) : std::string();
}

void instalar_sigint() {
#if defined(_WIN32)
    std::signal(SIGINT, ao_interromper);
#else
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = ao_interromper;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // sem SA_RESTART: Ctrl+C interrompe a leitura
    sigaction(SIGINT, &sa, nullptr);
#endif
}

}  // namespace

// ============================================================================
// Utilidades de texto
// ============================================================================

static bool eh_espaco(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' ||
           c == '\r' || c == '\f' || c == '\v';
}

static std::string trim_copy(const std::string& s) {
    std::size_t ini = 0;
    while (ini < s.size() && eh_espaco(static_cast<unsigned char>(s[ini]))) ++ini;
    std::size_t fim = s.size();
    while (fim > ini && eh_espaco(static_cast<unsigned char>(s[fim - 1]))) --fim;
    return s.substr(ini, fim - ini);
}

static void sanitizar_controles(std::string& s) {
    for (char& c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (u < 0x20 || u == 0x7F) c = ' ';
    }
}

static char minusculo_ascii(char c) {
    if (c >= 'A' && c <= 'Z') return static_cast<char>(c - 'A' + 'a');
    return c;
}

static std::string minusculas_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = minusculo_ascii(c);
    return out;
}

static void dividir_primeira_palavra(const std::string& linha,
                                     std::string& primeira,
                                     std::string& resto) {
    std::size_t p = 0;
    while (p < linha.size() && !eh_espaco(static_cast<unsigned char>(linha[p]))) ++p;
    primeira = linha.substr(0, p);
    resto = trim_copy(linha.substr(p));
}

enum class StatusLeitura {
    Ok,
    Fim,
    MuitoLonga,
    Erro
};

// Lê uma linha sem permitir que uma entrada gigante aloque memória sem limite.
// O teto e em bytes (std::string::size()): em UTF-8, um caractere acentuado
// ocupa 2+ bytes, entao o limite de caracteres visiveis e menor que max_bytes.
static StatusLeitura ler_linha_limitada(std::istream& in, std::string& out,
                                        std::size_t max_bytes) {
    out.clear();
    char c = 0;
    while (true) {
        if (!in.get(c)) {
            if (g_interrompido) return StatusLeitura::Erro;
            if (in.eof()) {
                if (!out.empty()) return StatusLeitura::Ok;
                return StatusLeitura::Fim;
            }
            return StatusLeitura::Erro;
        }

        if (c == '\n') return StatusLeitura::Ok;
        if (c == '\r') {
            if (in.peek() == '\n') in.get(c);
            return StatusLeitura::Ok;
        }

        if (out.size() >= max_bytes) {
            // Descarta o restante da linha para manter o stream sincronizado.
            while (in.get(c)) {
                if (c == '\n') break;
            }
            if (g_interrompido) return StatusLeitura::Erro;
            return StatusLeitura::MuitoLonga;
        }

        out.push_back(c);
    }
}

// ============================================================================
// Matemática
// ============================================================================

inline float gelu(float x) {
    return 0.5f * x * (1.0f + std::tanh(std::sqrt(2.0f / static_cast<float>(PI)) *
             (x + 0.044715f * x * x * x)));
}

inline float gelu_grad(float x) {
    float ta = std::sqrt(2.0f / static_cast<float>(PI)) *
               (x + 0.044715f * x * x * x);
    float tv = std::tanh(ta);
    return 0.5f * (1.0f + tv) +
           0.5f * x * (1.0f - tv * tv) * std::sqrt(2.0f / static_cast<float>(PI)) *
           (1.0f + 3.0f * 0.044715f * x * x);
}

// ============================================================================
// T5: normalizacao compativel com nmt_nfkc (NFKC) do sentencepiece
// ============================================================================
// Mesma rotina do main_train_eigen.cpp, para manter treino e chat alinhados.
// Cobre ordinais, elipse, super/subscritos, ligaduras, largura total, espacos
// Unicode, fracoes vulgares, numeros circulados/romanos e alguns simbolos.
// Nao altera o vocab.json nem o formato NATC v1.
#include "nfkc.hpp"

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
    return natacha::nfkc_normalizar(in);
}

[[maybe_unused]] static std::string normalizar_nfkc_legado(const std::string& in) {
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
// Tokenizador BPE v2 (mesma normalização/merges do main_train_eigen)
// ============================================================================

class Tokenizer {
public:
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<int, std::string> id_to_token;
    int vocab_size = 0;
    int unk_id = 0, bos_id = 1, eos_id = 2, pad_id = 3;

    // Marcador de fim de palavra (U+2581) usado como SUFIXO no BPE v2.
    static const std::string& word_marker() {
        static const std::string marker = "\xE2\x96\x81";  // ▁
        return marker;
    }

    static bool is_space(unsigned char c) {
        return eh_espaco(c);
    }

    static std::size_t utf8_char_len(unsigned char c) {
        if (c < 0x80) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
    }

    bool load(const std::string& path) {
        std::ifstream f(path);
        if (!f) {
            std::cerr << "ERRO: nao foi possivel abrir o vocab: " << path << "\n";
            return false;
        }

        json j;
        try {
            f >> j;
        } catch (const std::exception& e) {
            std::cerr << "ERRO: JSON invalido em " << path << ": " << e.what() << "\n";
            return false;
        }

        vocab.clear();
        id_to_token.clear();
        vocab_size = 0;

        auto adicionar = [&](const std::string& token, int id) -> bool {
            if (id < 0 || id >= MAX_VOCAB) {
                std::cerr << "ERRO: id fora do intervalo para o token '" << token
                          << "': " << id << "\n";
                return false;
            }
            auto it = id_to_token.find(id);
            if (it != id_to_token.end() && it->second != token) {
                std::cerr << "ERRO: id duplicado " << id << " no vocab ("
                          << it->second << " e " << token << ")\n";
                return false;
            }
            vocab[token] = id;
            id_to_token[id] = token;
            if (id + 1 > vocab_size) vocab_size = id + 1;
            return true;
        };

        if (j.is_object() && j.contains("id_para_palavra")) {
            const auto& arr = j.at("id_para_palavra");
            if (!arr.is_array()) {
                std::cerr << "ERRO: id_para_palavra nao e um array em " << path << "\n";
                return false;
            }
            for (std::size_t i = 0; i < arr.size(); ++i) {
                if (!arr[i].is_string() ||
                    !adicionar(arr[i].get<std::string>(), static_cast<int>(i))) {
                    return false;
                }
            }
        } else if (j.is_object()) {
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (!it.value().is_number_integer()) {
                    std::cerr << "ERRO: o id do token '" << it.key()
                              << "' nao e um inteiro em " << path << "\n";
                    return false;
                }
                if (!adicionar(it.key(), it.value().get<int>())) return false;
            }
        } else if (j.is_array()) {
            for (std::size_t i = 0; i < j.size(); ++i) {
                if (!j[i].is_string() ||
                    !adicionar(j[i].get<std::string>(), static_cast<int>(i))) {
                    return false;
                }
            }
        } else {
            std::cerr << "ERRO: o vocab deve ser um objeto {token: id} em " << path
                      << "\n";
            return false;
        }

        if (vocab.empty()) {
            std::cerr << "ERRO: vocab vazio: " << path << "\n";
            return false;
        }

        // Aceita as duas convencoes de nomes: a do BPE v2 (8000) e a do
        // BPE 16k (<|unk|>/<|bos|>/<|eos|>/<|pad|>).
        if (!(pegar_especial("<unk>", unk_id) ||
              pegar_especial("<|unk|>", unk_id)) ||
            !(pegar_especial("<s>", bos_id) ||
              pegar_especial("<|bos|>", bos_id)) ||
            !(pegar_especial("</s>", eos_id) ||
              pegar_especial("<|eos|>", eos_id)) ||
            !(pegar_especial("<pad>", pad_id) ||
              pegar_especial("<|pad|>", pad_id))) {
            std::cerr << "ERRO: vocab sem tokens especiais "
                         "(<unk>/<s>/</s>/<pad> ou <|unk|>/<|bos|>/<|eos|>/<|pad|>): "
                      << path << "\n";
            return false;
        }
        if (unk_id == bos_id || unk_id == eos_id || unk_id == pad_id ||
            bos_id == eos_id || bos_id == pad_id || eos_id == pad_id) {
            std::cerr << "ERRO: ids dos tokens especiais nao sao distintos.\n";
            return false;
        }

        return true;
    }

    // BPE por ordem de merges: os IDs do vocab.json preservam a ordem de
    // treino (menor id = merge mais antigo). O marcador ▁ entra como símbolo.
    void encode_word(const std::string& word, std::vector<int>& out) const {
        std::vector<std::string> syms;
        syms.reserve(word.size());
        for (std::size_t pos = 0; pos < word.size();) {
            std::size_t clen = utf8_char_len(static_cast<unsigned char>(word[pos]));
            if (clen == 0 || clen > word.size() - pos) clen = 1;
            syms.push_back(word.substr(pos, clen));
            pos += clen;
        }

        while (syms.size() > 1) {
            std::size_t best_i = syms.size();
            int best_id = 0;
            for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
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

    // Codifica texto puro. O BOS é opcional para permitir montar o histórico
    // sem repetir <s> a cada turno. T5: normaliza com nmt_nfkc antes de
    // tokenizar, alinhado ao treinador e ao vocab bpe_v2.
    std::vector<int> encode(const std::string& texto_bruto,
                            bool adicionar_bos = true,
                            bool adicionar_eos = false) const {
        const std::string text = normalizar_nfkc(texto_bruto);
        std::vector<int> t;
        if (adicionar_bos) t.push_back(bos_id);

        std::size_t i = 0;
        const std::size_t n = text.size();
        while (i < n) {
            while (i < n && is_space(static_cast<unsigned char>(text[i]))) ++i;
            if (i >= n) break;

            const std::size_t start = i;
            while (i < n && !is_space(static_cast<unsigned char>(text[i]))) ++i;

            std::string word = text.substr(start, i - start) + word_marker();
            encode_word(word, t);
        }

        if (adicionar_eos) t.push_back(eos_id);
        return t;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string joined;
        for (int id : ids) {
            if (id == bos_id || id == eos_id || id == pad_id)
                continue;
            if (id == unk_id) {
                // <unk> visivel: nao descarta o token (isso colaria subwords
                // vizinhas e esconderia caracteres desconhecidos).
                joined += "\xEF\xBF\xBD";  // U+FFFD (replacement character)
                continue;
            }
            auto it = id_to_token.find(id);
            if (it != id_to_token.end()) joined += it->second;
        }

        const std::string& marker = word_marker();
        std::string spaced;
        spaced.reserve(joined.size() + 8);
        for (std::size_t i = 0; i < joined.size();) {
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

private:
    bool pegar_especial(const std::string& nome, int& destino) const {
        auto it = vocab.find(nome);
        if (it == vocab.end()) return false;
        destino = it->second;
        return destino >= 0 && destino < vocab_size;
    }
};

// ============================================================================
// Leitura binária NATC validada
// ============================================================================

static bool ler_exato(std::ifstream& in, void* destino, std::size_t bytes,
                      const std::string& nome) {
    if (bytes == 0) return true;
    in.read(static_cast<char*>(destino), static_cast<std::streamsize>(bytes));
    if (static_cast<std::size_t>(in.gcount()) != bytes || in.bad()) {
        std::cerr << "ERRO: pesos: falha de leitura em " << nome
                  << " (esperado " << bytes << " bytes, lido " << in.gcount()
                  << ")." << std::endl;
        return false;
    }
    return true;
}

static bool ler_i32(std::ifstream& in, int32_t& valor, const std::string& nome) {
    return ler_exato(in, &valor, sizeof(valor), nome);
}

static bool ler_matriz(std::ifstream& in, MatrixXd& m, int linhas, int colunas,
                       const std::string& nome) {
    int32_t rows = 0, cols = 0;
    if (!ler_i32(in, rows, nome + ".rows") ||
        !ler_i32(in, cols, nome + ".cols")) {
        return false;
    }
    if (rows != linhas || cols != colunas) {
        std::cerr << "ERRO: pesos: dimensoes inesperadas em " << nome
                  << " (recebido " << rows << "x" << cols
                  << ", esperado " << linhas << "x" << colunas << ")."
                  << std::endl;
        return false;
    }
    if (linhas <= 0 || colunas <= 0) {
        std::cerr << "ERRO: pesos: dimensoes nao positivas em " << nome << "."
                  << std::endl;
        return false;
    }
    m.resize(linhas, colunas);
    return ler_exato(in, m.data(),
                     static_cast<std::size_t>(linhas) *
                         static_cast<std::size_t>(colunas) * sizeof(double),
                     nome + ".dados");
}

static bool ler_vetor(std::ifstream& in, VectorXd& v, int n,
                      const std::string& nome) {
    int32_t rows = 0, cols = 0;
    if (!ler_i32(in, rows, nome + ".rows") ||
        !ler_i32(in, cols, nome + ".cols")) {
        return false;
    }
    if (rows != n || cols != 1) {
        std::cerr << "ERRO: pesos: dimensoes inesperadas em " << nome
                  << " (recebido " << rows << "x" << cols
                  << ", esperado " << n << "x1)." << std::endl;
        return false;
    }
    if (n <= 0) {
        std::cerr << "ERRO: pesos: dimensao nao positiva em " << nome << "."
                  << std::endl;
        return false;
    }
    v.resize(n);
    return ler_exato(in, v.data(),
                     static_cast<std::size_t>(n) * sizeof(double),
                     nome + ".dados");
}

static std::uintmax_t tamanho_esperado_natc(int vocab, int dim, int layers,
                                             int max_seq, int ff_dim) {
    auto mat = [](std::uintmax_t r, std::uintmax_t c) {
        return 2 * sizeof(int32_t) + r * c * sizeof(double);
    };
    auto vec = [](std::uintmax_t n) {
        return 2 * sizeof(int32_t) + n * sizeof(double);
    };

    std::uintmax_t total = 6 * sizeof(int32_t);  // magic, version, vs, d, L, ms
    total += mat(vocab, dim) + mat(max_seq, dim);
    total += 2 * vec(dim);                   // final_ln.g / beta
    total += mat(vocab, dim) + vec(vocab);   // lm_head.W / b

    for (int l = 0; l < layers; ++l) {
        const auto d = static_cast<std::uintmax_t>(dim);
        const auto ff = static_cast<std::uintmax_t>(ff_dim);
        total += 2 * sizeof(int32_t);            // blk_dim, blk_ff
        total += 4 * (mat(d, d) + vec(d));       // q, k, v, out
        total += mat(ff, d) + vec(ff);           // fc1
        total += mat(d, ff) + vec(d);            // fc2
        total += 4 * vec(d);                     // ln1/ln2, g/beta
    }
    return total;
}

// ============================================================================
// Camadas do Transformer (mesmas do main_train_eigen)
// ============================================================================

struct Linear {
    int in_f = 0, out_f = 0;
    MatrixXd W;
    VectorXd b;

    Linear() = default;
    Linear(int in_f_, int out_f_) : in_f(in_f_), out_f(out_f_) {
        std::mt19937 rng(42);
        double scale = std::sqrt(6.0 / (in_f + out_f));
        std::uniform_real_distribution<double> dist(-scale, scale);
        W = MatrixXd::NullaryExpr(out_f, in_f, [&]() { return dist(rng); });
        b = VectorXd::Zero(out_f);
    }

    bool carregar(std::ifstream& in, int esperado_in, int esperado_out,
                  const std::string& nome) {
        if (!ler_matriz(in, W, esperado_out, esperado_in, nome + ".W") ||
            !ler_vetor(in, b, esperado_out, nome + ".b")) {
            return false;
        }
        in_f = esperado_in;
        out_f = esperado_out;
        return true;
    }

    MatrixXd forward(const MatrixXd& X) const {
        MatrixXd Y = X * W.transpose();
        for (int i = 0; i < X.rows(); ++i) Y.row(i) += b.transpose();
        return Y;
    }

    VectorXd forward_vec(const VectorXd& x) const {
        return W * x + b;
    }
};

struct LayerNorm {
    int dim = 0;
    VectorXd g, beta;

    LayerNorm() = default;
    LayerNorm(int d) : dim(d) {
        g = VectorXd::Ones(d);
        beta = VectorXd::Zero(d);
    }

    bool carregar(std::ifstream& in, int esperado_dim, const std::string& nome) {
        if (!ler_vetor(in, g, esperado_dim, nome + ".g") ||
            !ler_vetor(in, beta, esperado_dim, nome + ".beta")) {
            return false;
        }
        dim = esperado_dim;
        return true;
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

// Atenção causal single-head (mesma lógica do attention_eigen.cpp).
struct AttentionEigen {
    int dim = 0;
    Linear q_proj, k_proj, v_proj, out_proj;

    AttentionEigen() = default;
    AttentionEigen(int d) : dim(d), q_proj(d, d), k_proj(d, d),
                            v_proj(d, d), out_proj(d, d) {}

    bool carregar(std::ifstream& in, int esperado_dim,
                  const std::string& nome) {
        dim = esperado_dim;
        return q_proj.carregar(in, dim, dim, nome + ".q_proj") &&
               k_proj.carregar(in, dim, dim, nome + ".k_proj") &&
               v_proj.carregar(in, dim, dim, nome + ".v_proj") &&
               out_proj.carregar(in, dim, dim, nome + ".out_proj");
    }

    MatrixXd forward(const MatrixXd& X) const {
        MatrixXd Q = q_proj.forward(X);
        MatrixXd K = k_proj.forward(X);
        MatrixXd V = v_proj.forward(X);

        MatrixXd scores = (Q * K.transpose()) / std::sqrt(static_cast<double>(dim));

        int seq = scores.rows();
        for (int i = 0; i < seq; ++i)
            for (int j = i + 1; j < seq; ++j)
                scores(i, j) = -1e9;

        MatrixXd A(seq, seq);
        for (int i = 0; i < seq; ++i) {
            VectorXd row = scores.row(i).transpose();
            double mx = row.maxCoeff();
            VectorXd e = (row.array() - mx).exp();
            row = e / e.sum();
            A.row(i) = row.transpose();
        }

        MatrixXd attn_out = A * V;
        return out_proj.forward(attn_out);
    }
};

struct Block {
    int dim = 0, ff_dim = 0;
    AttentionEigen attn;
    Linear fc1, fc2;
    LayerNorm ln1, ln2;

    Block() = default;
    Block(int d, int ff) : dim(d), ff_dim(ff), attn(d),
                           fc1(d, ff), fc2(ff, d), ln1(d), ln2(d) {}

    bool carregar(std::ifstream& in, int esperado_dim, int esperado_ff,
                  int indice) {
        int32_t d = 0, ff = 0;
        const std::string prefixo = "bloco[" + std::to_string(indice) + "]";
        if (!ler_i32(in, d, prefixo + ".dim") ||
            !ler_i32(in, ff, prefixo + ".ff")) {
            return false;
        }
        if (d != esperado_dim || ff != esperado_ff || d <= 0 || ff <= 0) {
            std::cerr << "ERRO: pesos: dimensoes do " << prefixo
                      << " nao batem (recebido " << d << "/" << ff
                      << ", esperado " << esperado_dim << "/" << esperado_ff
                      << ")." << std::endl;
            return false;
        }
        dim = d;
        ff_dim = ff;
        return attn.carregar(in, dim, prefixo + ".attn") &&
               fc1.carregar(in, dim, ff_dim, prefixo + ".fc1") &&
               fc2.carregar(in, ff_dim, dim, prefixo + ".fc2") &&
               ln1.carregar(in, dim, prefixo + ".ln1") &&
               ln2.carregar(in, dim, prefixo + ".ln2");
    }

    MatrixXd forward(const MatrixXd& X) const {
        MatrixXd ln1o = ln1.forward(X);
        MatrixXd attn_out = attn.forward(ln1o);
        MatrixXd res1 = X + attn_out;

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
    int vocab_size = 0, dim = 0, layers = 0, max_seq = 0;
    MatrixXd emb, pos_emb;
    std::vector<Block> blocks;
    LayerNorm final_ln;
    Linear lm_head;

    TransformerModel() = default;

    bool carregar(const std::string& caminho, int vocab_esperado) {
        std::error_code ec;
        const std::uintmax_t tamanho =
            fs::file_size(caminho, ec);
        if (ec) {
            std::cerr << "ERRO: pesos: nao conseguiu obter o tamanho de "
                      << caminho << ": " << ec.message() << std::endl;
            return false;
        }

        std::ifstream in(caminho, std::ios::binary);
        if (!in) {
            std::cerr << "ERRO: pesos: nao conseguiu abrir " << caminho
                      << " para leitura." << std::endl;
            return false;
        }

        int32_t magic = 0, version = 0;
        if (!ler_i32(in, magic, "magic") ||
            !ler_i32(in, version, "version")) {
            return false;
        }
        if (magic != NATC_MAGIC || version != NATC_VERSION) {
            std::cerr << "ERRO: pesos: cabecalho NATC invalido (magic=0x"
                      << std::hex << magic << ", version=" << std::dec
                      << version << ")." << std::endl;
            return false;
        }

        int32_t vs = 0, d = 0, L = 0, ms = 0;
        if (!ler_i32(in, vs, "vocab_size") ||
            !ler_i32(in, d, "dim") ||
            !ler_i32(in, L, "layers") ||
            !ler_i32(in, ms, "max_seq")) {
            return false;
        }

        if (vs <= 0 || vs > MAX_VOCAB ||
            d <= 0 || d > MAX_DIM ||
            L <= 0 || L > MAX_LAYERS ||
            ms < 2 || ms > MAX_SEQ) {
            std::cerr << "ERRO: pesos: dimensoes invalidas no cabecalho: vocab="
                      << vs << " dim=" << d << " layers=" << L
                      << " max_seq=" << ms << "." << std::endl;
            return false;
        }
        if (vs != vocab_esperado) {
            std::cerr << "ERRO: pesos: vocab do modelo (" << vs
                      << ") difere do vocab carregado (" << vocab_esperado
                      << ")." << std::endl;
            return false;
        }

        const int ff_dim = 4 * d;
        if (ff_dim <= 0 || ff_dim > MAX_FF) {
            std::cerr << "ERRO: pesos: dimensao ff invalida: " << ff_dim
                      << "." << std::endl;
            return false;
        }

        const std::uintmax_t esperado =
            tamanho_esperado_natc(vs, d, L, ms, ff_dim);
        if (tamanho != esperado) {
            std::cerr << "ERRO: pesos: tamanho invalido para " << caminho
                      << " (esperado " << esperado << " bytes, encontrado "
                      << tamanho << ")." << std::endl;
            return false;
        }

        vocab_size = vs;
        dim = d;
        layers = L;
        max_seq = ms;

        if (!ler_matriz(in, emb, vocab_size, dim, "emb") ||
            !ler_matriz(in, pos_emb, max_seq, dim, "pos_emb") ||
            !final_ln.carregar(in, dim, "final_ln") ||
            !lm_head.carregar(in, dim, vocab_size, "lm_head")) {
            return false;
        }

        blocks.clear();
        blocks.resize(static_cast<std::size_t>(layers));
        for (int l = 0; l < layers; ++l) {
            if (!blocks[static_cast<std::size_t>(l)].carregar(
                    in, dim, ff_dim, l)) {
                return false;
            }
        }

        if (in.peek() != std::char_traits<char>::eof()) {
            std::cerr << "ERRO: pesos: bytes residuais ao final de "
                      << caminho << "." << std::endl;
            return false;
        }
        if (in.bad()) {
            std::cerr << "ERRO: pesos: falha de leitura ao final de "
                      << caminho << "." << std::endl;
            return false;
        }

        return true;
    }

    // Retorna os logits apenas da ULTIMA posicao: na geracao so ela alimenta a
    // amostragem do proximo token. O lm_head e [dim, vocab], entao evita-lo
    // para as demais posicoes economiza (s-1)*dim*vocab operacoes por passo,
    // sem alterar o resultado da ultima posicao.
    VectorXd forward_last_logits(const std::vector<int>& ids) const {
        const int s = static_cast<int>(ids.size());
        if (s <= 0 || s > max_seq) return VectorXd();

        MatrixXd X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = (ids[static_cast<std::size_t>(i)] < 0 ||
                       ids[static_cast<std::size_t>(i)] >= vocab_size)
                          ? 0
                          : ids[static_cast<std::size_t>(i)];
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXd h = X;
        for (const auto& blk : blocks) h = blk.forward(h);

        // LayerNorm e lm_head sao aplicados por posicao; processar apenas a
        // ultima linha reproduz exatamente logits.row(s-1) da versao anterior.
        const VectorXd ultimo = h.row(s - 1).transpose();
        return lm_head.forward_vec(final_ln.forward_vec(ultimo));
    }

    int amostrar(const VectorXd& logits, float temperatura, int top_k,
                 std::mt19937& rng) const {
        const int n = static_cast<int>(logits.size());
        if (n <= 0) return 0;

        if (!(temperatura > 0.0f)) {
            Eigen::Index melhor = 0;
            logits.maxCoeff(&melhor);
            return static_cast<int>(melhor);
        }

        struct Candidato {
            double score;
            int id;
            double peso;
        };

        std::vector<Candidato> cand;
        cand.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            double s = logits(i) / static_cast<double>(temperatura);
            if (!std::isfinite(s)) s = -std::numeric_limits<double>::infinity();
            cand.push_back({s, i, 0.0});
        }

        int k = (top_k > 0 && top_k < n) ? top_k : n;
        if (k < n) {
            std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                             [](const Candidato& a, const Candidato& b) {
                                 return a.score > b.score;
                             });
            cand.resize(static_cast<std::size_t>(k));
        }

        double mx = -std::numeric_limits<double>::infinity();
        for (const auto& c : cand) mx = std::max(mx, c.score);
        if (!std::isfinite(mx)) {
            // Distribuição degenerada: devolve o token de maior logit.
            return static_cast<int>(
                std::max_element(logits.data(), logits.data() + n) - logits.data());
        }

        double soma = 0.0;
        for (auto& c : cand) {
            c.peso = std::exp(c.score - mx);
            soma += c.peso;
        }
        if (!(soma > 0.0) || !std::isfinite(soma)) {
            return cand.front().id;
        }

        std::uniform_real_distribution<double> dist(0.0, soma);
        double r = dist(rng);
        double acc = 0.0;
        for (const auto& c : cand) {
            acc += c.peso;
            if (r <= acc) return c.id;
        }
        return cand.back().id;
    }

    std::vector<int> generate(const std::vector<int>& prompt, int max_new,
                              float temperatura, int top_k,
                              int bos_id, int eos_id,
                              std::mt19937& rng) const {
        std::vector<int> gen = prompt;
        if (gen.empty()) gen.push_back(bos_id);

        // Defesa extra: nunca deixe o contexto passar de pos_emb.
        if (gen.size() > static_cast<std::size_t>(max_seq)) {
            if (max_seq <= 1) {
                gen.resize(1);
            } else {
                std::vector<int> cortado;
                cortado.push_back(gen.front());
                const std::size_t manter = static_cast<std::size_t>(max_seq - 1);
                cortado.insert(cortado.end(), gen.end() - manter, gen.end());
                gen.swap(cortado);
            }
        }

        for (int st = 0; st < max_new; ++st) {
            if (g_interrompido) break;
            if (gen.size() >= static_cast<std::size_t>(max_seq)) break;

            const VectorXd logits = forward_last_logits(gen);
            if (logits.size() == 0) break;

            int proximo = amostrar(logits, temperatura, top_k, rng);
            if (proximo == eos_id) break;
            gen.push_back(proximo);
        }
        return gen;
    }
};

// ============================================================================
// CLI, ajuda e banner
// ============================================================================

struct Opcoes {
    std::string pesos;
    std::string vocab;
    int max_tokens = DEFAULT_MAX_TOKENS;
    float temperatura = DEFAULT_TEMPERATURA;
    int top_k = DEFAULT_TOP_K;
    std::uint32_t seed = DEFAULT_SEED;
};

static void imprimir_uso(const char* programa) {
    std::cout
        << "Uso: " << programa << " [opcoes]\n\n"
        << "Opcoes:\n"
        << "  --pesos ARQUIVO.bin   pesos NATC (padrao: procura em dados/embeddings)\n"
        << "  --vocab ARQUIVO.json  vocab BPE (padrao: bpe_v2/vocab.json)\n"
        << "  --max-tokens N        maximo de tokens gerados por resposta (padrao "
        << DEFAULT_MAX_TOKENS << ")\n"
        << "  --temp T              temperatura (padrao " << DEFAULT_TEMPERATURA
        << ", faixa 0.1 a 2.0)\n"
        << "  --top-k K             top-k sampling (padrao " << DEFAULT_TOP_K
        << "; 0 = desligado)\n"
        << "  --seed S              semente do gerador (padrao " << DEFAULT_SEED
        << ")\n"
        << "  -h, --help            mostra esta ajuda\n";
}

static void imprimir_banner() {
    static const char* linhas[5] = {
        "#   #  ###  #####  ###   #### #   #  ### ",
        "##  # #   #   #   #   # #    #   # #   #",
        "# # # #####   #   ##### #    ##### #####",
        "#  ## #   #   #   #   # #    #   # #   #",
        "#   # #   #   #   #   #  #### #   # #   #"
    };

    std::cout << "\n";
    for (const char* linha : linhas) {
        std::cout << cor("\033[36m") << linha << cor("\033[0m") << "\n";
    }
    std::cout << cor("\033[1m")
              << "Natacha - Transformer + Atencao Eigen (C++ puro)"
              << cor("\033[0m") << "\n";
    std::cout << "Comandos: ajuda | sair | limpar | temperatura <x> | debug\n\n";
}

static bool parse_int(const std::string& s, long long min,
                      long long max, long long& out) {
    try {
        std::size_t pos = 0;
        long long v = std::stoll(s, &pos);
        if (pos != s.size() || v < min || v > max) return false;
        out = v;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

static bool parse_float(const std::string& s, double min,
                        double max, double& out) {
    try {
        std::size_t pos = 0;
        double v = std::stod(s, &pos);
        if (pos != s.size() || !std::isfinite(v) || v < min || v > max)
            return false;
        out = v;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

static bool parse_seed(const std::string& s, std::uint32_t& out) {
    try {
        std::size_t pos = 0;
        unsigned long long v = std::stoull(s, &pos);
        if (pos != s.size() ||
            v > std::numeric_limits<std::uint32_t>::max()) {
            return false;
        }
        out = static_cast<std::uint32_t>(v);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

static bool parse_opcoes(int argc, char** argv, Opcoes& opt, bool& sair) {
    sair = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];

        auto exigir_valor = [&](const char* nome) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "ERRO: " << nome << " exige um valor." << std::endl;
                return nullptr;
            }
            return argv[++i];
        };

        if (a == "-h" || a == "--help") {
            imprimir_uso(argv[0]);
            sair = true;
            return true;
        }
        if (a == "--pesos") {
            const char* v = exigir_valor("--pesos");
            if (!v) return false;
            opt.pesos = v;
        } else if (a == "--vocab") {
            const char* v = exigir_valor("--vocab");
            if (!v) return false;
            opt.vocab = v;
        } else if (a == "--max-tokens") {
            const char* v = exigir_valor("--max-tokens");
            if (!v) return false;
            long long n = 0;
            if (!parse_int(v, 1, 1000000, n)) {
                std::cerr << "ERRO: --max-tokens invalido: " << v << std::endl;
                return false;
            }
            opt.max_tokens = static_cast<int>(n);
        } else if (a == "--temp") {
            const char* v = exigir_valor("--temp");
            if (!v) return false;
            double t = 0.0;
            if (!parse_float(v, 0.1, 2.0, t)) {
                std::cerr << "ERRO: --temp invalido (use 0.1 a 2.0): "
                          << v << std::endl;
                return false;
            }
            opt.temperatura = static_cast<float>(t);
        } else if (a == "--top-k") {
            const char* v = exigir_valor("--top-k");
            if (!v) return false;
            long long k = 0;
            if (!parse_int(v, 0, 1000000, k)) {
                std::cerr << "ERRO: --top-k invalido (use >= 0): " << v
                          << std::endl;
                return false;
            }
            opt.top_k = static_cast<int>(k);
        } else if (a == "--seed") {
            const char* v = exigir_valor("--seed");
            if (!v) return false;
            if (!parse_seed(v, opt.seed)) {
                std::cerr << "ERRO: --seed invalido: " << v << std::endl;
                return false;
            }
        } else {
            std::cerr << "ERRO: opcao desconhecida: " << a << std::endl;
            imprimir_uso(argv[0]);
            return false;
        }
    }
    return true;
}

static bool arquivo_regular(const std::string& caminho) {
    std::error_code ec;
    return fs::is_regular_file(caminho, ec) && !ec;
}

static std::string escolher_caminho(const std::string& explicito,
                                    const std::vector<std::string>& fallbacks,
                                    const char* tipo) {
    if (!explicito.empty()) {
        if (!arquivo_regular(explicito)) {
            std::cerr << "ERRO: " << tipo << " nao encontrado: "
                      << explicito << std::endl;
            return {};
        }
        return explicito;
    }

    for (const auto& c : fallbacks) {
        if (arquivo_regular(c)) return c;
    }

    std::cerr << "ERRO: " << tipo << " nao encontrado. Candidatos:\n";
    for (const auto& c : fallbacks) std::cerr << "  " << c << "\n";
    return {};
}

static void imprimir_ajuda_chat(int max_tokens, float temperatura,
                                int top_k, std::uint32_t seed) {
    std::cout
        << "Comandos:\n"
        << "  sair / exit / quit       encerra o chat\n"
        << "  ajuda / help             mostra esta mensagem\n"
        << "  limpar / clear           zera o contexto\n"
        << "  temperatura [X]          mostra ou ajusta (0.1 a 2.0)\n"
        << "  debug                    liga/desliga detalhes tecnicos\n\n"
        << "Geracao: max_tokens=" << max_tokens
        << " temp=" << temperatura
        << " top_k=" << top_k
        << " seed=" << seed << "\n";
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    g_cor = usar_cor();
    instalar_sigint();
    imprimir_banner();

    Opcoes opt;
    bool sair_cli = false;
    if (!parse_opcoes(argc, argv, opt, sair_cli)) {
        return 2;
    }
    if (sair_cli) return 0;

    // Nao inclui bpe/vocab.json: ele tem o mesmo tamanho (8000) do bpe_v2,
    // mas IDs diferentes; usa-lo como fallback silencioso trocaria os tokens
    // e produziria ruido. Se o bpe_v2 nao existir, falhe cedo (ou exija
    // --vocab explicito) em vez de parear o checkpoint com o vocab errado.
    const std::vector<std::string> vocab_fallbacks = {
        "dados/embeddings/holdout/fase6/bpe_v2/vocab.json",
        "../dados/embeddings/holdout/fase6/bpe_v2/vocab.json",
        "dados/embeddings/vocab_local.json",
        "../dados/embeddings/vocab_local.json"
    };
    const std::vector<std::string> pesos_fallbacks = {
        "dados/embeddings/output_pesos.bin",
        "../dados/embeddings/output_pesos.bin",
        "dados/embeddings/output_pesos.json",
        "../dados/embeddings/output_pesos.json"
    };

    const std::string vocab_path = escolher_caminho(
        opt.vocab, vocab_fallbacks, "vocab");
    if (vocab_path.empty()) return 1;

    Tokenizer tokenizer;
    if (!tokenizer.load(vocab_path)) return 1;

    const std::string pesos_path = escolher_caminho(
        opt.pesos, pesos_fallbacks, "pesos");
    if (pesos_path.empty()) return 1;

    TransformerModel modelo;
    if (!modelo.carregar(pesos_path, tokenizer.vocab_size)) {
        std::cerr << "ERRO: falha ao carregar pesos " << pesos_path << std::endl;
        return 1;
    }

    // Reserva ao menos 1 token para a entrada atual e 1 para o BOS, para que
    // --max-tokens alto nunca zere o orcamento de texto do usuario.
    const int max_tokens_maximo = std::max(1, modelo.max_seq - 2);
    if (opt.max_tokens > max_tokens_maximo) {
        std::cerr << "AVISO: max_tokens=" << opt.max_tokens
                  << " excede o orcamento de max_seq=" << modelo.max_seq
                  << "; ajustado para " << max_tokens_maximo
                  << " (preservando ao menos 1 token de entrada)." << std::endl;
        opt.max_tokens = max_tokens_maximo;
    }
    if (opt.top_k > modelo.vocab_size) {
        opt.top_k = modelo.vocab_size;
    }

    std::cout << "Vocab: " << tokenizer.vocab_size << " tokens (" << vocab_path
              << ")\n";
    std::cout << "Pesos: " << pesos_path << "\n";
    std::cout << "Modelo: " << modelo.layers << "L/" << modelo.dim << "d/"
              << modelo.max_seq << "seq | heads=1 (atencao eigen)\n";
    std::cout << "Geracao: max_tokens=" << opt.max_tokens
              << " temp=" << opt.temperatura
              << " top_k=" << opt.top_k
              << " seed=" << opt.seed << "\n\n";

    std::vector<int> historico_ids;
    bool debug = false;
    std::mt19937 rng(opt.seed);

    std::cout << "=== Chat iniciado. Digite 'ajuda' ou 'sair'. ===\n\n";

    std::string entrada;
    while (!g_interrompido) {
        std::cout << cor("\033[32m") << "Voce: " << cor("\033[0m");
        std::cout.flush();

        const StatusLeitura status = ler_linha_limitada(
            std::cin, entrada, MAX_ENTRADA);

        if (g_interrompido) {
            std::cout << "\nNatacha: Interrompido (Ctrl+C). Ate mais!\n";
            break;
        }
        if (status == StatusLeitura::Fim) {
            std::cout << "\nNatacha: Ate mais! Vou ficar de olho no Felix.\n";
            break;
        }
        if (status == StatusLeitura::Erro) {
            std::cerr << "\nERRO: falha ao ler a entrada do terminal.\n";
            return 1;
        }
        if (status == StatusLeitura::MuitoLonga) {
            std::cout << "Natacha: entrada muito longa (limite de "
                      << MAX_ENTRADA << " bytes, cerca de "
                      << MAX_ENTRADA / 2 << " caracteres acentuados).\n";
            continue;
        }

        sanitizar_controles(entrada);
        entrada = trim_copy(entrada);

        if (entrada.empty()) {
            std::cout << "Natacha: ...\n";
            continue;
        }

        std::string comando, resto;
        dividir_primeira_palavra(entrada, comando, resto);
        const std::string cmd = minusculas_ascii(comando);

        auto exigir_sem_argumentos = [&](const char* nome) -> bool {
            if (!resto.empty()) {
                std::cout << "Natacha: o comando '" << nome
                          << "' nao aceita argumentos.\n";
                return false;
            }
            return true;
        };

        if (cmd == "sair" || cmd == "exit" || cmd == "quit") {
            if (!exigir_sem_argumentos(cmd.c_str())) continue;
            std::cout << "Natacha: Ate mais! Vou ficar de olho no Felix.\n";
            break;
        }
        if (cmd == "ajuda" || cmd == "help") {
            if (!exigir_sem_argumentos(cmd.c_str())) continue;
            imprimir_ajuda_chat(opt.max_tokens, opt.temperatura,
                                opt.top_k, opt.seed);
            continue;
        }
        if (cmd == "limpar" || cmd == "clear") {
            if (!exigir_sem_argumentos(cmd.c_str())) continue;
            historico_ids.clear();
            std::cout << "Natacha: Contexto limpo.\n";
            continue;
        }
        if (cmd == "debug") {
            if (!exigir_sem_argumentos(cmd.c_str())) continue;
            debug = !debug;
            std::cout << "Natacha: debug "
                      << (debug ? "ligado" : "desligado") << ".\n";
            continue;
        }
        if (cmd == "temperatura") {
            if (resto.empty()) {
                std::cout << "Natacha: temperatura atual = "
                          << opt.temperatura << "\n";
                continue;
            }
            std::string arg, extra;
            dividir_primeira_palavra(resto, arg, extra);
            double t = 0.0;
            if (!extra.empty() || !parse_float(arg, 0.1, 2.0, t)) {
                std::cout << "Natacha: formato invalido. Use: temperatura 0.8 "
                             "(faixa 0.1 a 2.0)\n";
                continue;
            }
            opt.temperatura = static_cast<float>(t);
            std::cout << "Natacha: temperatura ajustada para "
                      << opt.temperatura << "\n";
            continue;
        }

        // Contrato de turnos treinado (B3/B4): o turno atual e formatado como
        // "Usuário: <entrada> Natacha:" e o histórico guarda turnos completos
        // no mesmo formato, com alternância explícita de papéis.
        const std::vector<int> entrada_ids = tokenizer.encode(
            "Usuário: " + entrada + " Natacha:", false, false);
        const std::vector<int> marcador_usuario =
            tokenizer.encode("Usuário:", false, false);
        const std::vector<int> marcador_usuario_sem_dois_pontos =
            tokenizer.encode("Usuário", false, false);

        // 1 token fica para o BOS e 1 para a entrada atual; o restante e
        // reservado para a geracao. Assim, havendo entrada tokenizada,
        // prompt_tokens >= 2 (respeitando max_seq).
        const std::size_t limite_texto = static_cast<std::size_t>(
            std::max(1, modelo.max_seq - opt.max_tokens - 1));

        // Prioriza a entrada atual: ela reserva ate limite_texto tokens e so
        // e truncada pelo inicio se sozinha nao couber. O historico ocupa o
        // espaco restante, descartando primeiro os tokens mais antigos.
        const std::size_t espaco_entrada =
            std::min(entrada_ids.size(), limite_texto);
        const std::size_t inicio_entrada =
            entrada_ids.size() - espaco_entrada;
        const std::size_t espaco_historico =
            limite_texto - espaco_entrada;
        const std::size_t inicio_historico =
            historico_ids.size() > espaco_historico
                ? historico_ids.size() - espaco_historico
                : 0;

        std::vector<int> texto_ids;
        texto_ids.reserve(historico_ids.size() + entrada_ids.size());
        texto_ids.insert(texto_ids.end(),
                         historico_ids.begin() +
                             static_cast<std::ptrdiff_t>(inicio_historico),
                         historico_ids.end());
        texto_ids.insert(texto_ids.end(),
                         entrada_ids.begin() +
                             static_cast<std::ptrdiff_t>(inicio_entrada),
                         entrada_ids.end());

        std::vector<int> prompt;
        prompt.reserve(1 + texto_ids.size());
        prompt.push_back(tokenizer.bos_id);
        prompt.insert(prompt.end(), texto_ids.begin(), texto_ids.end());

        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<int> gerado = modelo.generate(
            prompt, opt.max_tokens, opt.temperatura, opt.top_k,
            tokenizer.bos_id, tokenizer.eos_id, rng);
        const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();

        std::vector<int> novos;
        if (gerado.size() > prompt.size()) {
            novos.assign(gerado.begin() +
                             static_cast<std::ptrdiff_t>(prompt.size()),
                         gerado.end());
        }
        // B4: a geracao ja encerra no EOS. Se o modelo comecar a emitir o
        // proximo prefixo "Usuário:" antes de encerrar, corta esse prefixo
        // da resposta exibida e gravada no historico.
        auto corte_usuario =
            std::search(novos.begin(), novos.end(), marcador_usuario.begin(),
                        marcador_usuario.end());
        if (corte_usuario == novos.end()) {
            corte_usuario = std::search(
                novos.begin(), novos.end(),
                marcador_usuario_sem_dois_pontos.begin(),
                marcador_usuario_sem_dois_pontos.end());
        }
        if (corte_usuario != novos.end()) {
            novos.erase(corte_usuario, novos.end());
        }
        std::string resposta = trim_copy(tokenizer.decode(novos));
        if (resposta.empty()) {
            resposta = "Ainda nao aprendi nada sobre isso.";
        }

        std::cout << "Natacha: " << resposta << "\n";
        if (debug) {
            std::cout << "   [debug] tempo=" << dt << " ms"
                      << " prompt_tokens=" << prompt.size()
                      << " gerados=" << novos.size()
                      << " temp=" << opt.temperatura
                      << " top_k=" << opt.top_k
                      << " seed=" << opt.seed << "\n";
        }
        std::cout << "\n";

        if (g_interrompido) {
            std::cout << "Natacha: Interrompido (Ctrl+C). Ate mais!\n";
            break;
        }

        // B3/B4: guarda o turno completo no contrato treinado
        // ("Usuário: <entrada> Natacha: <resposta>"), preservando a
        // alternância explícita de papéis no contexto multi-turno.
        historico_ids.insert(historico_ids.end(), entrada_ids.begin(),
                             entrada_ids.end());
        historico_ids.insert(historico_ids.end(), novos.begin(), novos.end());
        if (historico_ids.size() > MAX_HISTORICO_TOKENS) {
            historico_ids.erase(
                historico_ids.begin(),
                historico_ids.end() -
                    static_cast<std::ptrdiff_t>(MAX_HISTORICO_TOKENS));
        }
    }

    std::cout << "\n=== Chat encerrado. ===\n";
    return 0;
}
