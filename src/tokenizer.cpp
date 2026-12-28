#include "tokenizer.h"

#include "unicode_data.h"

#include <climits>
#include <stdexcept>

static void append_utf8(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out += (char) cp;
    } else if (cp < 0x800) {
        out += (char) (0xC0 | (cp >> 6));
        out += (char) (0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char) (0xE0 | (cp >> 12));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    } else {
        out += (char) (0xF0 | (cp >> 18));
        out += (char) (0x80 | ((cp >> 12) & 0x3F));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    }
}

// invalid sequences become U+FFFD
static std::vector<uint32_t> decode_utf8(const std::string & s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t c = (uint8_t) s[i];
        int      len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        uint32_t cp  = len == 1 ? c : len == 2 ? c & 0x1F : len == 3 ? c & 0x0F : c & 0x07;
        bool     ok  = len > 0 && i + len <= s.size();
        for (int k = 1; ok && k < len; k++) {
            const uint8_t cc = (uint8_t) s[i + k];
            ok = (cc & 0xC0) == 0x80;
            cp = (cp << 6) | (cc & 0x3F);
        }
        static const uint32_t min_cp[] = { 0, 0, 0x80, 0x800, 0x10000 };
        ok = ok && cp >= min_cp[len] && cp <= 0x10FFFF && !(cp >= 0xD800 && cp <= 0xDFFF);
        out.push_back(ok ? cp : 0xFFFD);
        i += ok ? len : 1;
    }
    return out;
}

template <size_t N> static bool in_ranges(const uint32_t (&ranges)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp > ranges[mid][1]) {
            lo = mid + 1;
        } else if (cp < ranges[mid][0]) {
            hi = mid;
        } else {
            return true;
        }
    }
    return false;
}

static bool is_letter(uint32_t c) { return in_ranges(unicode_letters, c); }
static bool is_number(uint32_t c) { return in_ranges(unicode_numbers, c); }
static bool is_newline(uint32_t c) { return c == '\r' || c == '\n'; }
static bool is_space(uint32_t c) {
    return (c >= 9 && c <= 13) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
static bool is_other(uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); }

// length of a contraction ('s, 't, 're, ...) starting at i, or 0
static size_t match_contraction(const std::vector<uint32_t> & cp, size_t i) {
    if (cp[i] != '\'') {
        return 0;
    }
    auto at = [&](size_t k) -> uint32_t {
        const uint32_t c = k < cp.size() ? cp[k] : 0;
        return c >= 'A' && c <= 'Z' ? c + 32 : c;
    };
    const uint32_t a = at(i + 1), b = at(i + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') {
        return 2;
    }
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
        return 3;
    }
    return 0;
}

std::vector<std::string> tokenizer::split(const std::string & text) {
    const std::vector<uint32_t> cp = decode_utf8(text);
    const size_t                n  = cp.size();
    std::vector<std::string>    out;

    size_t i = 0;
    while (i < n) {
        size_t e = i + match_contraction(cp, i);

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if (e == i) {
            size_t j = i;
            if (!is_letter(cp[j]) && !is_newline(cp[j]) && !is_number(cp[j])) {
                j++;
            }
            size_t k = j;
            while (k < n && is_letter(cp[k])) {
                k++;
            }
            if (k > j) {
                e = k;
            }
        }
        // \p{N}
        if (e == i && is_number(cp[i])) {
            e = i + 1;
        }
        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        if (e == i) {
            size_t j = i + (cp[i] == ' ' ? 1 : 0);
            size_t k = j;
            while (k < n && is_other(cp[k])) {
                k++;
            }
            if (k > j) {
                while (k < n && is_newline(cp[k])) {
                    k++;
                }
                e = k;
            }
        }
        // whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (e == i) {
            size_t run = i, last_newline = i;
            while (run < n && is_space(cp[run])) {
                run++;
                if (is_newline(cp[run - 1])) {
                    last_newline = run;
                }
            }
            if (last_newline > i) {
                e = last_newline;
            } else if (run < n && run - i > 1) {
                e = run - 1; // leave one space for the next word
            } else {
                e = run;
            }
        }

        std::string piece;
        for (; i < e; i++) {
            append_utf8(piece, cp[i]);
        }
        out.push_back(std::move(piece));
    }
    return out;
}

void tokenizer::init(const std::vector<std::string> & tokens,
                     const std::vector<std::string> & merges,
                     const std::vector<int32_t> & added_tokens) {
    // GPT-2 maps every byte to a printable code point
    uint32_t next = 256;
    for (uint32_t b = 0; b < 256; b++) {
        const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        byte_to_unicode[b].clear();
        append_utf8(byte_to_unicode[b], printable ? b : next++);
    }

    for (size_t i = 0; i < tokens.size(); i++) {
        token_to_id[tokens[i]] = (int32_t) i;
    }
    for (size_t i = 0; i < merges.size(); i++) {
        merge_rank[merges[i]] = (int) i;
    }
    for (int32_t id : added_tokens) {
        added.emplace_back(tokens.at(id), id);
    }
}

void tokenizer::bpe(const std::string & word, std::vector<int32_t> & out) const {
    std::vector<std::string> sym;
    for (unsigned char c : word) {
        sym.push_back(byte_to_unicode[c]);
    }

    while (sym.size() > 1) {
        int    best = INT_MAX;
        size_t pos  = 0;
        for (size_t i = 0; i + 1 < sym.size(); i++) {
            const auto it = merge_rank.find(sym[i] + " " + sym[i + 1]);
            if (it != merge_rank.end() && it->second < best) {
                best = it->second;
                pos  = i;
            }
        }
        if (best == INT_MAX) {
            break;
        }
        sym[pos] += sym[pos + 1];
        sym.erase(sym.begin() + pos + 1);
    }

    for (const auto & s : sym) {
        const auto it = token_to_id.find(s);
        if (it == token_to_id.end()) {
            throw std::runtime_error("tokenizer: symbol missing from the vocabulary");
        }
        out.push_back(it->second);
    }
}

std::vector<int32_t> tokenizer::encode(const std::string & text) const {
    std::vector<int32_t> out;
    size_t               pos = 0;
    while (pos < text.size()) {
        // next added token, e.g. <|im_start|>
        size_t                                  at  = std::string::npos;
        const std::pair<std::string, int32_t> * tok = nullptr;
        for (const auto & a : added) {
            const size_t p = text.find(a.first, pos);
            if (p < at) {
                at  = p;
                tok = &a;
            }
        }
        for (const auto & piece : split(text.substr(pos, tok ? at - pos : std::string::npos))) {
            bpe(piece, out);
        }
        if (!tok) {
            break;
        }
        out.push_back(tok->second);
        pos = at + tok->first.size();
    }
    return out;
}
