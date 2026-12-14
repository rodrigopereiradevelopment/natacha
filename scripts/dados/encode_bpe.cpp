// scripts/dados/medir_corpus.cpp
//
// Mede um corpus de texto com o tokenizador BPE v2 usado no treino:
// linhas, palavras, tokens, linhas curtas, URLs, caixa alta e duplicatas
// exatas.  Feito em C++ para varrer ~6 GB em poucos minutos.
//
// Compilar:
//   g++ -std=c++17 -O3 -I src/embeddings scripts/dados/medir_corpus.cpp \
//       -o /tmp/opencode/medir_corpus
//
// Usar:
//   /tmp/opencode/medir_corpus ARQUIVO VOCAB_JSON [saida.json]

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "json.hpp"

using json = nlohmann::json;

// ---------------------------------------------------------------------------
// NFKC (mesma rotina de src/embeddings/main_train_eigen.cpp)
// ---------------------------------------------------------------------------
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

        if (cp == 0x00A0 || cp == 0x1680 ||
            (cp >= 0x2000 && cp <= 0x200A) ||
            cp == 0x2028 || cp == 0x2029 ||
            cp == 0x202F || cp == 0x205F || cp == 0x3000) {
            out.push_back(' ');
            continue;
        }
        if (cp >= 0xFF01 && cp <= 0xFF5E) {
            out.push_back(static_cast<char>(cp - 0xFEE0));
            continue;
        }
        if (cp >= 0x2080 && cp <= 0x2089) {
            out.push_back(static_cast<char>('0' + (cp - 0x2080)));
            continue;
        }
        if (cp >= 0x2460 && cp <= 0x2473) {
            unsigned n = cp - 0x2460 + 1;
            if (n >= 10) out.push_back(static_cast<char>('0' + n / 10));
            out.push_back(static_cast<char>('0' + n % 10));
            continue;
        }
        if (cp == 0x24EA) { out.push_back('0'); continue; }
        if (const char* r = nfkc_roman(cp)) { out += r; continue; }

        switch (cp) {
            case 0x00AA: out.push_back('a'); break;
            case 0x00BA: out.push_back('o'); break;
            case 0x00B9: out.push_back('1'); break;
            case 0x00B2: out.push_back('2'); break;
            case 0x00B3: out.push_back('3'); break;
            case 0x00B5: nfkc_append_utf8(out, 0x03BC); break;
            case 0x00BC: out.push_back('1'); nfkc_append_utf8(out, 0x2044); out.push_back('4'); break;
            case 0x00BD: out.push_back('1'); nfkc_append_utf8(out, 0x2044); out.push_back('2'); break;
            case 0x00BE: out.push_back('3'); nfkc_append_utf8(out, 0x2044); out.push_back('4'); break;
            case 0x2011: nfkc_append_utf8(out, 0x2010); break;
            case 0x2026: out += "..."; break;
            case 0x2105: out += "c/o"; break;
            case 0x2116: out += "No"; break;
            case 0x2120: out += "SM"; break;
            case 0x2121: out += "TEL"; break;
            case 0x2122: out += "TM"; break;
            case 0x2126: nfkc_append_utf8(out, 0x03A9); break;
            case 0x212A: out.push_back('K'); break;
            case 0x212B: nfkc_append_utf8(out, 0x00C5); break;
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

// ---------------------------------------------------------------------------
// BPE v2 (mesmo algoritmo de main_train_eigen.cpp)
// ---------------------------------------------------------------------------
struct BPETokenizer {
    std::unordered_map<std::string, int> vocab;
    int unk_id = 0;
    // Cache palavra+▁ -> (tokens, unks).  O corpus tem alta repetição e isso
    // evita refazer o BPE para "de▁", "a▁", "que▁" bilhões de vezes.
    mutable std::unordered_map<std::string, std::uint32_t> cache;
    static constexpr std::size_t CACHE_MAX = 4'000'000;

    static const std::string& word_marker() {
        static const std::string marker = "\xE2\x96\x81";  // ▁
        return marker;
    }

    static bool is_space(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' ||
               c == '\r' || c == '\f' || c == '\v';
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
            std::cerr << "Erro: nao foi possivel abrir o vocab: " << path << "\n";
            return false;
        }
        json j;
        try {
            f >> j;
        } catch (const std::exception& e) {
            std::cerr << "Erro: JSON invalido em " << path << ": " << e.what() << "\n";
            return false;
        }
        for (auto it = j.begin(); it != j.end(); ++it) {
            vocab[it.key()] = it.value().get<int>();
        }
        return !vocab.empty();
    }

    void encode_word(const std::string& word, std::uint64_t& n_tokens,
                     std::uint64_t& n_unk) const {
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
            ++n_tokens;
            if (it == vocab.end() || it->second == unk_id) ++n_unk;
        }
    }

    void encode(const std::string& texto_bruto, std::uint64_t& n_tokens,
                std::uint64_t& n_unk) const {
        const std::string text = normalizar_nfkc(texto_bruto);
        std::size_t i = 0;
        const std::size_t n = text.size();
        while (i < n) {
            while (i < n && is_space(static_cast<unsigned char>(text[i]))) ++i;
            if (i >= n) break;
            const std::size_t start = i;
            while (i < n && !is_space(static_cast<unsigned char>(text[i]))) ++i;
            std::string word = text.substr(start, i - start) + word_marker();

            auto it = cache.find(word);
            if (it != cache.end()) {
                n_tokens += it->second >> 16;
                n_unk += it->second & 0xFFFF;
                continue;
            }
            std::uint64_t nt = 0, nu = 0;
            encode_word(word, nt, nu);
            n_tokens += nt;
            n_unk += nu;
            if (cache.size() >= CACHE_MAX) cache.clear();
            cache.emplace(std::move(word), static_cast<std::uint32_t>(
                (std::min<std::uint64_t>(nt, 0xFFFF) << 16) |
                 std::min<std::uint64_t>(nu, 0xFFFF)));
        }
    }

    // Variante que devolve os ids (para validar paridade com sentencepiece).
    void encode_ids_word(const std::string& word, std::vector<int>& out) const {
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

    std::vector<int> encode_ids(const std::string& texto_bruto) const {
        const std::string text = normalizar_nfkc(texto_bruto);
        std::vector<int> out;
        std::size_t i = 0;
        const std::size_t n = text.size();
        while (i < n) {
            while (i < n && is_space(static_cast<unsigned char>(text[i]))) ++i;
            if (i >= n) break;
            const std::size_t start = i;
            while (i < n && !is_space(static_cast<unsigned char>(text[i]))) ++i;
            std::string word = text.substr(start, i - start) + word_marker();
            encode_ids_word(word, out);
        }
        return out;
    }
};




// ---------------------------------------------------------------------------
// Le linhas do stdin e imprime os ids (separados por espaco) no stdout.
// Sem bos/eos, para comparar com sp.encode(texto).
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "uso: encode_bpe VOCAB_JSON < linhas.txt\n";
        return 2;
    }
    BPETokenizer tk;
    if (!tk.load(argv[1])) return 1;
    std::string linha;
    std::ios::sync_with_stdio(false);
    while (std::getline(std::cin, linha)) {
        auto ids = tk.encode_ids(linha);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i) std::cout << ' ';
            std::cout << ids[i];
        }
        std::cout << '\n';
    }
    return 0;
}
