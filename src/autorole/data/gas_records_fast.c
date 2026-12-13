/* Optional host parser. Any unsupported syntax or unsafe arithmetic sends
 * the complete input back to the canonical Python Decimal implementation. */
#include <stddef.h>
#include <stdint.h>

static int space(unsigned char c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

static const char *skip(const char *p, const char *end) {
    while (p < end && space(*p)) ++p;
    return p;
}

/* Accept at most 12 whole and 6 fractional digits. The largest scaled value
 * is < 10^18. Wider tokens, exponents, signs and extra precision use Python. */
static const char *resistance(const char *p, const char *end, int64_t *value) {
    static const int scale[] = {1000000, 100000, 10000, 1000, 100, 10, 1};
    const char *first = p;
    int64_t v = 0;
    while (p < end && (unsigned)(*p - '0') <= 9) {
        if (p - first == 12) return NULL;
        v = v * 10 + (*p++ - '0');
    }
    if (p == first) return NULL;
    size_t digits = 0;
    if (p < end && *p == '.') {
        ++p;
        while (p < end && (unsigned)(*p - '0') <= 9) {
            if (digits == 6) return NULL;
            v = v * 10 + (*p++ - '0');
            ++digits;
        }
    }
    if (!v || (p < end && !space(*p))) return NULL;
    *value = v * scale[digits];
    return skip(p, end);
}

/* The caller supplies zero-initialized sums and counts. */
int autorole_gas_records_parse(const char *const *lines, const size_t *lengths, size_t rows,
                               int width, int64_t *sums, int *counts,
                               int *width_out, int64_t *last_out) {
    int previous = -1;
    for (size_t row = 0; row < rows; ++row) {
        if (lengths[row] > 8192) return 0;
        const char *end = lines[row] + lengths[row];
        const char *p = skip(lines[row], end);
        if (!width) {
            for (const char *q = p; q < end; q = skip(q, end)) {
                ++width;
                while (q < end && !space(*q)) ++q;
            }
            if (width != 91 && width != 92) return 0;
        }
        if (p == end || (unsigned)(*p - '0') > 9) return 0;
        int now = 0;
        while (p < end && (unsigned)(*p - '0') <= 9) {
            now = now * 10 + (*p++ - '0');
            if (now > 1000000) return 0;
        }
        if (p == end || !space(*p) || now <= previous ||
            (previous >= 0 && previous < 80000 && now - previous > 20)) return 0;
        previous = now;
        for (int i = 0; i < 10; ++i) {
            p = skip(p, end);
            if (p == end) return 0;
            while (p < end && !space(*p)) {
                if ((unsigned char)*p >= 128 || (*p >= 28 && *p <= 31)) return 0;
                ++p;
            }
        }
        p = skip(p, end);
        int64_t *bin = now < 80000 ? sums + (now / 1000) * 72 : NULL;
        if (bin) ++counts[now / 1000];
        for (int node = 0; node < 9; ++node) {
            if (node || width == 92) {
                if (end - p < 2 || *p != '1' || !space(p[1])) return 0;
                p = skip(p + 2, end);
            }
            for (int c = 0; c < 8; ++c) {
                int64_t value;
                p = resistance(p, end, &value);
                if (!p) return 0;
                if (bin) {
                    if (*bin > INT64_MAX - value) return 0;
                    *bin++ += value;
                }
            }
        }
        if (p != end) return 0;
    }
    *width_out = width;
    *last_out = previous;
    return previous >= 0;
}
