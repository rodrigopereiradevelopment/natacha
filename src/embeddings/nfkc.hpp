// nfkc.hpp -- NFKC compativel com o nmt_nfkc do sentencepiece.
//
// Usa as tabelas geradas em nfkc_tabela.hpp (scripts/dados/gerar_nfkc_header.py):
//   - expansao NFKC por codepoint;
//   - ordenacao canonica por combining class;
//   - composicao canonica (inclui Hangul algoritmico).
//
// Ajustes deliberados para bater com o sentencepiece:
//   - U+FFFD (byte invalido) vira espaco (nmt_nfkc: U+FFFD -> whitespace);
//   - U+200B/U+200C/U+FEFF/U+2028/U+2029 viram espaco;
//   - \t \n \v \f \r viram espaco;
//   - controles C0 (exceto NUL) e DEL sao removidos.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "nfkc_tabela.hpp"

namespace natacha {

inline const char* nfkc_map_lookup(std::uint32_t cp) {
    std::size_t lo = 0, hi = nfkc_tab::kMapSize;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        const std::uint32_t c = nfkc_tab::kMap[mid].cp;
        if (c == cp) return nfkc_tab::kMap[mid].repl;
        if (c < cp) lo = mid + 1; else hi = mid;
    }
    return nullptr;
}

inline const char* nfkc_override_lookup(std::uint32_t cp) {
    std::size_t lo = 0, hi = nfkc_tab::kOverrideSize;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        const std::uint32_t c = nfkc_tab::kOverride[mid].cp;
        if (c == cp) return nfkc_tab::kOverride[mid].repl;
        if (c < cp) lo = mid + 1; else hi = mid;
    }
    return nullptr;
}

inline std::uint8_t nfkc_ccc_lookup(std::uint32_t cp) {
    std::size_t lo = 0, hi = nfkc_tab::kCccSize;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        const std::uint32_t c = nfkc_tab::kCcc[mid].cp;
        if (c == cp) return nfkc_tab::kCcc[mid].ccc;
        if (c < cp) lo = mid + 1; else hi = mid;
    }
    return 0;
}

inline std::uint32_t nfkc_comp_lookup(std::uint32_t a, std::uint32_t b) {
    std::size_t lo = 0, hi = nfkc_tab::kCompSize;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        const nfkc_tab::CompEntry& e = nfkc_tab::kComp[mid];
        if (e.a == a && e.b == b) return e.c;
        if (e.a < a || (e.a == a && e.b < b)) lo = mid + 1; else hi = mid;
    }
    return 0;
}

inline std::uint32_t nfkc_hangul_compose(std::uint32_t a, std::uint32_t b) {
    if (a >= 0x1100 && a <= 0x1112 && b >= 0x1161 && b <= 0x1175) {
        return 0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
    }
    if (a >= 0xAC00 && a <= 0xD7A3 && ((a - 0xAC00) % 28) == 0 &&
        b >= 0x11A8 && b <= 0x11C2) {
        return a + (b - 0x11A7);
    }
    return 0;
}

inline std::uint32_t nfkc_decode(const std::string& s, std::size_t& i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { ++i; return c; }
    std::size_t len = 0;
    std::uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
    else { ++i; return 0xFFFD; }
    if (i + len > s.size()) { ++i; return 0xFFFD; }
    for (std::size_t k = 1; k < len; ++k) {
        const unsigned char cc = static_cast<unsigned char>(s[i + k]);
        if ((cc & 0xC0) != 0x80) { ++i; return 0xFFFD; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    i += len;
    return cp;
}

inline std::uint32_t nfkc_decode_ptr(const char*& p) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (c < 0x80) { ++p; return c; }
    std::size_t len = 0;
    std::uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
    else { ++p; return 0xFFFD; }
    for (std::size_t k = 1; k < len; ++k) {
        const unsigned char cc = static_cast<unsigned char>(p[k]);
        if ((cc & 0xC0) != 0x80) { ++p; return 0xFFFD; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    p += len;
    return cp;
}

inline void nfkc_append_utf8(std::string& out, std::uint32_t cp) {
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

// Retorna true se o codepoint foi tratado (removido ou virou espaco).
inline bool nfkc_special(std::uint32_t cp, std::vector<std::uint32_t>& out) {
    if (cp == 0xFFFD || cp == 0x200B || cp == 0x200C || cp == 0xFEFF ||
        cp == 0x2028 || cp == 0x2029) {
        out.push_back(' ');
        return true;
    }
    if (cp >= 0x09 && cp <= 0x0D) { out.push_back(' '); return true; }
    if ((cp >= 0x01 && cp <= 0x08) || (cp >= 0x0E && cp <= 0x1F) ||
        cp == 0x7F) {
        return true;
    }
    return false;
}

inline void nfkc_append_expanded(std::vector<std::uint32_t>& out,
                                 std::uint32_t cp) {
    // Excecoes do nmt_nfkc (vencem a tabela NFKC e os ajustes fixos).
    if (const char* over = nfkc_override_lookup(cp)) {
        const char* p = over;
        while (*p) {
            const std::uint32_t c = nfkc_decode_ptr(p);
            if (c == ' ') out.push_back(' '); else out.push_back(c);
        }
        return;
    }
    if (nfkc_special(cp, out)) return;
    const char* repl = nfkc_map_lookup(cp);
    if (repl) {
        const char* p = repl;
        while (*p) out.push_back(nfkc_decode_ptr(p));
    } else {
        out.push_back(cp);
    }
}

inline void nfkc_ordenar_canonico(std::vector<std::uint32_t>& cps) {
    for (std::size_t i = 1; i < cps.size(); ++i) {
        const std::uint8_t cc = nfkc_ccc_lookup(cps[i]);
        if (cc == 0) continue;
        std::size_t j = i;
        while (j > 0) {
            const std::uint8_t pc = nfkc_ccc_lookup(cps[j - 1]);
            if (pc <= cc) break;
            cps[j] = cps[j - 1];
            --j;
        }
        cps[j] = cps[i];
    }
}

inline void nfkc_compor(std::vector<std::uint32_t>& cps) {
    std::vector<std::uint32_t> out;
    out.reserve(cps.size());
    std::size_t starter = 0;
    bool has_starter = false;
    std::uint8_t last_cc = 0;
    for (std::uint32_t cp : cps) {
        const std::uint8_t cc = nfkc_ccc_lookup(cp);
        if (has_starter && (last_cc < cc || last_cc == 0)) {
            std::uint32_t comp = nfkc_comp_lookup(out[starter], cp);
            if (!comp) comp = nfkc_hangul_compose(out[starter], cp);
            if (comp) {
                out[starter] = comp;
                last_cc = 0;
                continue;
            }
        }
        if (cc == 0) {
            starter = out.size();
            has_starter = true;
        }
        last_cc = cc;
        out.push_back(cp);
    }
    cps.swap(out);
}

inline std::string nfkc_normalizar(const std::string& in) {
    std::vector<std::uint32_t> cps;
    cps.reserve(in.size());
    std::size_t i = 0;
    while (i < in.size()) {
        nfkc_append_expanded(cps, nfkc_decode(in, i));
    }
    nfkc_ordenar_canonico(cps);
    nfkc_compor(cps);

    std::string out;
    out.reserve(in.size() + 8);
    for (std::uint32_t cp : cps) nfkc_append_utf8(out, cp);
    return out;
}

}  // namespace natacha
