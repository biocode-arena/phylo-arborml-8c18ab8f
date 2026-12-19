#include "likelihood.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <omp.h>
#include <stdexcept>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define ARBORML_HAS_X86_SIMD 1
#else
#define ARBORML_HAS_X86_SIMD 0
#endif

namespace arborml {

namespace {

constexpr double kMinBlen = 1e-8;
constexpr double kMaxBlen = 10.0;
constexpr double kScaleThresh = 0x1p-256;
constexpr double kScaleStep = 0x1p256;
constexpr double kScaleInvStep = 0x1p-256;
constexpr double kLogScaleStep = 256.0 * 0.693147180559945309417232121458176568;  // 256 * ln(2)

#if ARBORML_HAS_X86_SIMD
bool cpu_supports_avx2_fma() {
    static const bool supported = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
    return supported;
}

__attribute__((target("avx2,fma")))
inline void load_4x4_cols(const double* P, __m256d cols[4]) {
    cols[0] = _mm256_set_pd(P[12], P[8], P[4], P[0]);
    cols[1] = _mm256_set_pd(P[13], P[9], P[5], P[1]);
    cols[2] = _mm256_set_pd(P[14], P[10], P[6], P[2]);
    cols[3] = _mm256_set_pd(P[15], P[11], P[7], P[3]);
}

__attribute__((target("avx2,fma")))
inline __m256d matvec4_avx2(const __m256d cols[4], const double* c) {
    __m256d r = _mm256_mul_pd(cols[0], _mm256_set1_pd(c[0]));
    r = _mm256_fmadd_pd(cols[1], _mm256_set1_pd(c[1]), r);
    r = _mm256_fmadd_pd(cols[2], _mm256_set1_pd(c[2]), r);
    r = _mm256_fmadd_pd(cols[3], _mm256_set1_pd(c[3]), r);
    return r;
}

// Transpose 20x20 row-major P into 20 column-vectors of 5 __m256d (20 doubles) each.
// cols[j][g] = {P[4*g+0][j], P[4*g+1][j], P[4*g+2][j], P[4*g+3][j]}
__attribute__((target("avx2,fma")))
inline void load_20x20_cols(const double* P, __m256d cols[20][5]) {
    for (int j = 0; j < 20; ++j) {
        for (int g = 0; g < 5; ++g) {
            int r = g * 4;
            cols[j][g] = _mm256_set_pd(P[(r + 3) * 20 + j], P[(r + 2) * 20 + j],
                                       P[(r + 1) * 20 + j], P[(r + 0) * 20 + j]);
        }
    }
}

__attribute__((target("avx2,fma")))
inline void matvec20_avx2(const __m256d cols[20][5], const double* c, __m256d out[5]) {
    __m256d c0 = _mm256_set1_pd(c[0]);
    out[0] = _mm256_mul_pd(cols[0][0], c0);
    out[1] = _mm256_mul_pd(cols[0][1], c0);
    out[2] = _mm256_mul_pd(cols[0][2], c0);
    out[3] = _mm256_mul_pd(cols[0][3], c0);
    out[4] = _mm256_mul_pd(cols[0][4], c0);
    for (int j = 1; j < 20; ++j) {
        __m256d cj = _mm256_set1_pd(c[j]);
        out[0] = _mm256_fmadd_pd(cols[j][0], cj, out[0]);
        out[1] = _mm256_fmadd_pd(cols[j][1], cj, out[1]);
        out[2] = _mm256_fmadd_pd(cols[j][2], cj, out[2]);
        out[3] = _mm256_fmadd_pd(cols[j][3], cj, out[3]);
        out[4] = _mm256_fmadd_pd(cols[j][4], cj, out[4]);
    }
}

__attribute__((target("avx2,fma")))
inline double hsum_m256d(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_add_sd(lo, shuf));
}

__attribute__((target("avx2,fma")))
inline double hmax_m256d(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_max_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_max_sd(lo, shuf));
}

__attribute__((target("avx2,fma")))
void combine_dna_g4_int_int_avx2(size_t pat_lo, size_t pat_hi,
                                 const double* __restrict P0, const double* __restrict P1,
                                 const double* __restrict buf0, const int32_t* __restrict sc0,
                                 const double* __restrict buf1, const int32_t* __restrict sc1,
                                 double* __restrict out_buf, int32_t* __restrict out_sc) {
    __m256d c0[4][4], c1[4][4];
    for (int k = 0; k < 4; ++k) {
        load_4x4_cols(P0 + k * 16, c0[k]);
        load_4x4_cols(P1 + k * 16, c1[k]);
    }
    const __m256d scale_up = _mm256_set1_pd(kScaleStep);
    for (size_t pat = pat_lo; pat < pat_hi; ++pat) {
        const double* u0 = buf0 + pat * 16;
        const double* u1 = buf1 + pat * 16;
        double* dst = out_buf + pat * 16;
        __m256d r0 = _mm256_mul_pd(matvec4_avx2(c0[0], u0), matvec4_avx2(c1[0], u1));
        __m256d r1 = _mm256_mul_pd(matvec4_avx2(c0[1], u0 + 4), matvec4_avx2(c1[1], u1 + 4));
        __m256d r2 = _mm256_mul_pd(matvec4_avx2(c0[2], u0 + 8), matvec4_avx2(c1[2], u1 + 8));
        __m256d r3 = _mm256_mul_pd(matvec4_avx2(c0[3], u0 + 12), matvec4_avx2(c1[3], u1 + 12));
        double mx = hmax_m256d(_mm256_max_pd(_mm256_max_pd(r0, r1), _mm256_max_pd(r2, r3)));
        int32_t sc = sc0[pat] + sc1[pat];
        while (mx > 0.0 && mx < kScaleThresh) {
            r0 = _mm256_mul_pd(r0, scale_up);
            r1 = _mm256_mul_pd(r1, scale_up);
            r2 = _mm256_mul_pd(r2, scale_up);
            r3 = _mm256_mul_pd(r3, scale_up);
            mx *= kScaleStep;
            sc += 1;
        }
        if (mx > 0x1p64) {
            const __m256d scale_dn = _mm256_set1_pd(kScaleInvStep);
            while (mx > 0x1p64) {
                r0 = _mm256_mul_pd(r0, scale_dn);
                r1 = _mm256_mul_pd(r1, scale_dn);
                r2 = _mm256_mul_pd(r2, scale_dn);
                r3 = _mm256_mul_pd(r3, scale_dn);
                mx *= kScaleInvStep;
                sc -= 1;
            }
        }
        _mm256_storeu_pd(dst, r0);
        _mm256_storeu_pd(dst + 4, r1);
        _mm256_storeu_pd(dst + 8, r2);
        _mm256_storeu_pd(dst + 12, r3);
        out_sc[pat] = sc;
    }
}

__attribute__((target("avx2,fma")))
void combine_dna_g4_int_leaf_avx2(size_t pat_lo, size_t pat_hi,
                                  const double* __restrict P0, const double* __restrict leafP1,
                                  const double* __restrict buf0, const int32_t* __restrict sc0,
                                  const uint8_t* __restrict data1,
                                  double* __restrict out_buf, int32_t* __restrict out_sc) {
    __m256d c0[4][4];
    for (int k = 0; k < 4; ++k) load_4x4_cols(P0 + k * 16, c0[k]);
    const __m256d scale_up = _mm256_set1_pd(kScaleStep);
    for (size_t pat = pat_lo; pat < pat_hi; ++pat) {
        const double* u0 = buf0 + pat * 16;
        double* dst = out_buf + pat * 16;
        const size_t code = data1[pat];
        __m256d r0 = _mm256_mul_pd(matvec4_avx2(c0[0], u0), _mm256_loadu_pd(leafP1 + (0 * 16 + code) * 4));
        __m256d r1 = _mm256_mul_pd(matvec4_avx2(c0[1], u0 + 4), _mm256_loadu_pd(leafP1 + (1 * 16 + code) * 4));
        __m256d r2 = _mm256_mul_pd(matvec4_avx2(c0[2], u0 + 8), _mm256_loadu_pd(leafP1 + (2 * 16 + code) * 4));
        __m256d r3 = _mm256_mul_pd(matvec4_avx2(c0[3], u0 + 12), _mm256_loadu_pd(leafP1 + (3 * 16 + code) * 4));
        double mx = hmax_m256d(_mm256_max_pd(_mm256_max_pd(r0, r1), _mm256_max_pd(r2, r3)));
        int32_t sc = sc0[pat];
        while (mx > 0.0 && mx < kScaleThresh) {
            r0 = _mm256_mul_pd(r0, scale_up);
            r1 = _mm256_mul_pd(r1, scale_up);
            r2 = _mm256_mul_pd(r2, scale_up);
            r3 = _mm256_mul_pd(r3, scale_up);
            mx *= kScaleStep;
            sc += 1;
        }
        if (mx > 0x1p64) {
            const __m256d scale_dn = _mm256_set1_pd(kScaleInvStep);
            while (mx > 0x1p64) {
                r0 = _mm256_mul_pd(r0, scale_dn);
                r1 = _mm256_mul_pd(r1, scale_dn);
                r2 = _mm256_mul_pd(r2, scale_dn);
                r3 = _mm256_mul_pd(r3, scale_dn);
                mx *= kScaleInvStep;
                sc -= 1;
            }
        }
        _mm256_storeu_pd(dst, r0);
        _mm256_storeu_pd(dst + 4, r1);
        _mm256_storeu_pd(dst + 8, r2);
        _mm256_storeu_pd(dst + 12, r3);
        out_sc[pat] = sc;
    }
}

__attribute__((target("avx2,fma")))
void combine_dna_g4_leaf_leaf_avx2(size_t pat_lo, size_t pat_hi,
                                   const double* __restrict leafP0, const double* __restrict leafP1,
                                   const uint8_t* __restrict data0, const uint8_t* __restrict data1,
                                   double* __restrict out_buf, int32_t* __restrict out_sc) {
    for (size_t pat = pat_lo; pat < pat_hi; ++pat) {
        const size_t c0 = data0[pat];
        const size_t c1 = data1[pat];
        double* dst = out_buf + pat * 16;
        _mm256_storeu_pd(dst, _mm256_mul_pd(_mm256_loadu_pd(leafP0 + c0 * 4), _mm256_loadu_pd(leafP1 + c1 * 4)));
        _mm256_storeu_pd(dst + 4, _mm256_mul_pd(_mm256_loadu_pd(leafP0 + (16 + c0) * 4), _mm256_loadu_pd(leafP1 + (16 + c1) * 4)));
        _mm256_storeu_pd(dst + 8, _mm256_mul_pd(_mm256_loadu_pd(leafP0 + (32 + c0) * 4), _mm256_loadu_pd(leafP1 + (32 + c1) * 4)));
        _mm256_storeu_pd(dst + 12, _mm256_mul_pd(_mm256_loadu_pd(leafP0 + (48 + c0) * 4), _mm256_loadu_pd(leafP1 + (48 + c1) * 4)));
        out_sc[pat] = 0;
    }
}

__attribute__((target("avx2,fma")))
void combine_prot20_avx2(size_t pat_lo, size_t pat_hi, int K, int run_t,
                         const double* __restrict P0, const double* __restrict P1,
                         const double* __restrict leafP0, const double* __restrict leafP1,
                         const double* __restrict buf0, const int32_t* __restrict sc0,
                         const double* __restrict buf1, const int32_t* __restrict sc1,
                         const uint8_t* __restrict data0, const uint8_t* __restrict data1,
                         double* __restrict out_buf, int32_t* __restrict out_sc) {
    __m256d c0[8][20][5], c1[8][20][5];
    for (int k = 0; k < K; ++k) {
        if (!data0) load_20x20_cols(P0 + static_cast<size_t>(k) * 400, c0[k]);
        if (!data1) load_20x20_cols(P1 + static_cast<size_t>(k) * 400, c1[k]);
    }
    const __m256d scale_up = _mm256_set1_pd(kScaleStep);
    const size_t pstr = static_cast<size_t>(K) * 20;

    #pragma omp parallel for num_threads(run_t) schedule(static) if(run_t > 1)
    for (size_t pat = pat_lo; pat < pat_hi; ++pat) {
        double* dst = out_buf + pat * pstr;
        int32_t sc = (data0 ? 0 : sc0[pat]) + (data1 ? 0 : sc1[pat]);
        const size_t code0 = data0 ? data0[pat] : 0;
        const size_t code1 = data1 ? data1[pat] : 0;
        __m256d mxv = _mm256_setzero_pd();
        for (int k = 0; k < K; ++k) {
            __m256d v0[5], v1[5];
            if (data0) {
                const double* lp = leafP0 + (static_cast<size_t>(k) * 24 + code0) * 20;
                for (int g = 0; g < 5; ++g) v0[g] = _mm256_loadu_pd(lp + g * 4);
            } else {
                matvec20_avx2(c0[k], buf0 + pat * pstr + k * 20, v0);
            }
            if (data1) {
                const double* lp = leafP1 + (static_cast<size_t>(k) * 24 + code1) * 20;
                for (int g = 0; g < 5; ++g) v1[g] = _mm256_loadu_pd(lp + g * 4);
            } else {
                matvec20_avx2(c1[k], buf1 + pat * pstr + k * 20, v1);
            }
            double* dk = dst + k * 20;
            for (int g = 0; g < 5; ++g) {
                __m256d r = _mm256_mul_pd(v0[g], v1[g]);
                mxv = _mm256_max_pd(mxv, r);
                _mm256_storeu_pd(dk + g * 4, r);
            }
        }
        double mx = hmax_m256d(mxv);
        if (mx > 0.0 && mx < kScaleThresh) {
            while (mx < kScaleThresh) {
                for (size_t i = 0; i < pstr; i += 4) {
                    _mm256_storeu_pd(dst + i, _mm256_mul_pd(_mm256_loadu_pd(dst + i), scale_up));
                }
                mx *= kScaleStep;
                sc += 1;
            }
        } else if (mx > 0x1p64) {
            const __m256d scale_dn = _mm256_set1_pd(kScaleInvStep);
            while (mx > 0x1p64) {
                for (size_t i = 0; i < pstr; i += 4) {
                    _mm256_storeu_pd(dst + i, _mm256_mul_pd(_mm256_loadu_pd(dst + i), scale_dn));
                }
                mx *= kScaleInvStep;
                sc -= 1;
            }
        }
        out_sc[pat] = sc;
    }
}

__attribute__((target("avx2,fma")))
double fused_spr_dna_g4_avx2(size_t pat_lo, size_t pat_hi,
                             const double* __restrict P0, const double* __restrict P1,
                             const double* __restrict leafP1, const double* __restrict leaf_px,
                             const double* __restrict buf0, const int32_t* __restrict sc0,
                             const double* __restrict buf1, const int32_t* __restrict sc1,
                             const uint8_t* __restrict data1,
                             const double* __restrict px_buf, const int32_t* __restrict px_sc,
                             const uint8_t* __restrict data_x,
                             const double* __restrict cw, const uint32_t* __restrict weights) {
    __m256d c0[4][4], c1[4][4];
    for (int k = 0; k < 4; ++k) load_4x4_cols(P0 + k * 16, c0[k]);
    if (!data1) {
        for (int k = 0; k < 4; ++k) load_4x4_cols(P1 + k * 16, c1[k]);
    }
    double lnL = 0.0;
    for (size_t pat = pat_lo; pat < pat_hi; ++pat) {
        const double* u0 = buf0 + pat * 16;
        const size_t code1 = data1 ? data1[pat] : 0;
        const size_t codex = data_x ? data_x[pat] : 0;
        int32_t sc = sc0[pat] + (data1 ? 0 : sc1[pat]) + (data_x ? 0 : px_sc[pat]);
        double L = 0.0;
        for (int k = 0; k < 4; ++k) {
            __m256d v0 = matvec4_avx2(c0[k], u0 + k * 4);
            __m256d v1 = data1 ? _mm256_loadu_pd(leafP1 + (static_cast<size_t>(k) * 16 + code1) * 4)
                               : matvec4_avx2(c1[k], buf1 + pat * 16 + k * 4);
            __m256d px = data_x ? _mm256_loadu_pd(leaf_px + (static_cast<size_t>(k) * 16 + codex) * 4)
                                : _mm256_loadu_pd(px_buf + pat * 16 + k * 4);
            __m256d prod = _mm256_mul_pd(_mm256_mul_pd(v0, v1), px);
            L += cw[k] * hsum_m256d(prod);
        }
        if (L <= 0.0) L = 1e-300;
        lnL += static_cast<double>(weights[pat]) * (std::log(L) - static_cast<double>(sc) * kLogScaleStep);
    }
    return lnL;
}

__attribute__((target("avx2,fma")))
double fused_spr_prot20_avx2(size_t pat_lo, size_t pat_hi, int K, int run_t,
                             const double* __restrict P0, const double* __restrict P1,
                             const double* __restrict leafP1, const double* __restrict leaf_px,
                             const double* __restrict buf0, const int32_t* __restrict sc0,
                             const double* __restrict buf1, const int32_t* __restrict sc1,
                             const uint8_t* __restrict data1,
                             const double* __restrict px_buf, const int32_t* __restrict px_sc,
                             const uint8_t* __restrict data_x,
                             const double* __restrict cw, const uint32_t* __restrict weights) {
    __m256d c0[8][20][5], c1[8][20][5];
    for (int k = 0; k < K; ++k) {
        load_20x20_cols(P0 + static_cast<size_t>(k) * 400, c0[k]);
        if (!data1) load_20x20_cols(P1 + static_cast<size_t>(k) * 400, c1[k]);
    }
    const size_t pstr = static_cast<size_t>(K) * 20;
    const size_t n_p = pat_hi - pat_lo;
    std::vector<double> loc(run_t, 0.0);

    #pragma omp parallel num_threads(run_t) if(run_t > 1)
    {
        int tid = (run_t > 1) ? omp_get_thread_num() : 0;
        size_t chunk = (n_p + run_t - 1) / run_t;
        size_t s_lo = pat_lo + static_cast<size_t>(tid) * chunk;
        size_t s_hi = std::min(pat_hi, s_lo + chunk);
        double sl = 0.0;
        for (size_t pat = s_lo; pat < s_hi; ++pat) {
            const size_t code1 = data1 ? data1[pat] : 0;
            const size_t codex = data_x ? data_x[pat] : 0;
            int32_t sc = sc0[pat] + (data1 ? 0 : sc1[pat]) + (data_x ? 0 : px_sc[pat]);
            double L = 0.0;
            for (int k = 0; k < K; ++k) {
                __m256d v0[5], v1[5];
                matvec20_avx2(c0[k], buf0 + pat * pstr + k * 20, v0);
                if (data1) {
                    const double* lp = leafP1 + (static_cast<size_t>(k) * 24 + code1) * 20;
                    for (int g = 0; g < 5; ++g) v1[g] = _mm256_loadu_pd(lp + g * 4);
                } else {
                    matvec20_avx2(c1[k], buf1 + pat * pstr + k * 20, v1);
                }
                const double* px = data_x ? (leaf_px + (static_cast<size_t>(k) * 24 + codex) * 20)
                                          : (px_buf + pat * pstr + k * 20);
                __m256d acc = _mm256_setzero_pd();
                for (int g = 0; g < 5; ++g) {
                    acc = _mm256_fmadd_pd(_mm256_mul_pd(v0[g], v1[g]), _mm256_loadu_pd(px + g * 4), acc);
                }
                L += cw[k] * hsum_m256d(acc);
            }
            if (L <= 0.0) L = 1e-300;
            sl += static_cast<double>(weights[pat]) * (std::log(L) - static_cast<double>(sc) * kLogScaleStep);
        }
        loc[tid] = sl;
    }
    double sum = 0.0;
    for (int t = 0; t < run_t; ++t) sum += loc[t];
    return sum;
}

__attribute__((target("avx2,fma")))
void edge_derivs_dna_g4_int_int_avx2(size_t pat_lo, size_t pat_hi,
                                     const double* __restrict P, const double* __restrict dP,
                                     const double* __restrict d2P,
                                     const double* __restrict pi, const double* __restrict cw,
                                     const double* __restrict buf0, const int32_t* __restrict sc0,
                                     const double* __restrict buf1, const int32_t* __restrict sc1,
                                     const uint32_t* __restrict weights,
                                     double& out_lnL, double& out_d1, double& out_d2) {
    __m256d cP[4][4], cdP[4][4], cd2P[4][4];
    for (int k = 0; k < 4; ++k) {
        load_4x4_cols(P + k * 16, cP[k]);
        load_4x4_cols(dP + k * 16, cdP[k]);
        load_4x4_cols(d2P + k * 16, cd2P[k]);
    }
    const __m256d vpi = _mm256_loadu_pd(pi);
    double sl = 0.0, sd1 = 0.0, sd2 = 0.0;
    for (size_t pat = pat_lo; pat < pat_hi; ++pat) {
        const double* u0 = buf0 + pat * 16;
        const double* u1 = buf1 + pat * 16;
        double L = 0.0, dL = 0.0, d2L = 0.0;
        for (int k = 0; k < 4; ++k) {
            __m256d pu0 = _mm256_mul_pd(vpi, _mm256_loadu_pd(u0 + k * 4));
            const double* v1 = u1 + k * 4;
            double wk = cw[k];
            L += wk * hsum_m256d(_mm256_mul_pd(pu0, matvec4_avx2(cP[k], v1)));
            dL += wk * hsum_m256d(_mm256_mul_pd(pu0, matvec4_avx2(cdP[k], v1)));
            d2L += wk * hsum_m256d(_mm256_mul_pd(pu0, matvec4_avx2(cd2P[k], v1)));
        }
        if (L <= 0.0) L = 1e-300;
        double wp = static_cast<double>(weights[pat]);
        int32_t sc = sc0[pat] + sc1[pat];
        double invL = 1.0 / L;
        double r1 = dL * invL;
        sl += wp * (std::log(L) - static_cast<double>(sc) * kLogScaleStep);
        sd1 += wp * r1;
        sd2 += wp * (d2L * invL - r1 * r1);
    }
    out_lnL = sl;
    out_d1 = sd1;
    out_d2 = sd2;
}

__attribute__((target("avx2,fma")))
void edge_derivs_dna_g4_int_leaf_avx2(size_t pat_lo, size_t pat_hi,
                                      const double* __restrict leafP, const double* __restrict leafdP,
                                      const double* __restrict leafd2P,
                                      const double* __restrict pi, const double* __restrict cw,
                                      const double* __restrict buf0, const int32_t* __restrict sc0,
                                      const uint8_t* __restrict data1,
                                      const uint32_t* __restrict weights,
                                      double& out_lnL, double& out_d1, double& out_d2) {
    const __m256d vpi = _mm256_loadu_pd(pi);
    double sl = 0.0, sd1 = 0.0, sd2 = 0.0;
    for (size_t pat = pat_lo; pat < pat_hi; ++pat) {
        const double* u0 = buf0 + pat * 16;
        const size_t code = data1[pat];
        double L = 0.0, dL = 0.0, d2L = 0.0;
        for (int k = 0; k < 4; ++k) {
            __m256d pu0 = _mm256_mul_pd(vpi, _mm256_loadu_pd(u0 + k * 4));
            size_t off = (static_cast<size_t>(k) * 16 + code) * 4;
            double wk = cw[k];
            L += wk * hsum_m256d(_mm256_mul_pd(pu0, _mm256_loadu_pd(leafP + off)));
            dL += wk * hsum_m256d(_mm256_mul_pd(pu0, _mm256_loadu_pd(leafdP + off)));
            d2L += wk * hsum_m256d(_mm256_mul_pd(pu0, _mm256_loadu_pd(leafd2P + off)));
        }
        if (L <= 0.0) L = 1e-300;
        double wp = static_cast<double>(weights[pat]);
        int32_t sc = sc0[pat];
        double invL = 1.0 / L;
        double r1 = dL * invL;
        sl += wp * (std::log(L) - static_cast<double>(sc) * kLogScaleStep);
        sd1 += wp * r1;
        sd2 += wp * (d2L * invL - r1 * r1);
    }
    out_lnL = sl;
    out_d1 = sd1;
    out_d2 = sd2;
}

__attribute__((target("avx2,fma")))
void edge_derivs_prot20_int_int_avx2(size_t pat_lo, size_t pat_hi, int K, int run_t,
                                     const double* __restrict P, const double* __restrict dP,
                                     const double* __restrict d2P,
                                     const double* __restrict pi, const double* __restrict cw,
                                     const double* __restrict buf0, const int32_t* __restrict sc0,
                                     const double* __restrict buf1, const int32_t* __restrict sc1,
                                     const uint32_t* __restrict weights,
                                     double& out_lnL, double& out_d1, double& out_d2) {
    __m256d cP[8][20][5], cdP[8][20][5], cd2P[8][20][5];
    for (int k = 0; k < K; ++k) {
        load_20x20_cols(P + static_cast<size_t>(k) * 400, cP[k]);
        load_20x20_cols(dP + static_cast<size_t>(k) * 400, cdP[k]);
        load_20x20_cols(d2P + static_cast<size_t>(k) * 400, cd2P[k]);
    }
    __m256d vpi[5];
    for (int g = 0; g < 5; ++g) vpi[g] = _mm256_loadu_pd(pi + g * 4);
    const size_t pstr = static_cast<size_t>(K) * 20;
    const size_t n_p = pat_hi - pat_lo;
    std::vector<double> l_lnL(run_t, 0.0), l_d1(run_t, 0.0), l_d2(run_t, 0.0);

    #pragma omp parallel num_threads(run_t) if(run_t > 1)
    {
        int tid = (run_t > 1) ? omp_get_thread_num() : 0;
        size_t chunk = (n_p + run_t - 1) / run_t;
        size_t s_lo = pat_lo + static_cast<size_t>(tid) * chunk;
        size_t s_hi = std::min(pat_hi, s_lo + chunk);
        double sl = 0.0, sd1 = 0.0, sd2 = 0.0;
        for (size_t pat = s_lo; pat < s_hi; ++pat) {
            const double* u0 = buf0 + pat * pstr;
            const double* u1 = buf1 + pat * pstr;
            double L = 0.0, dL = 0.0, d2L = 0.0;
            for (int k = 0; k < K; ++k) {
                __m256d pu0[5], v0[5], vd[5], vd2[5];
                for (int g = 0; g < 5; ++g) pu0[g] = _mm256_mul_pd(vpi[g], _mm256_loadu_pd(u0 + k * 20 + g * 4));
                const double* v1 = u1 + k * 20;
                matvec20_avx2(cP[k], v1, v0);
                matvec20_avx2(cdP[k], v1, vd);
                matvec20_avx2(cd2P[k], v1, vd2);
                __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd(), a2 = _mm256_setzero_pd();
                for (int g = 0; g < 5; ++g) {
                    a0 = _mm256_fmadd_pd(pu0[g], v0[g], a0);
                    a1 = _mm256_fmadd_pd(pu0[g], vd[g], a1);
                    a2 = _mm256_fmadd_pd(pu0[g], vd2[g], a2);
                }
                double wk = cw[k];
                L += wk * hsum_m256d(a0);
                dL += wk * hsum_m256d(a1);
                d2L += wk * hsum_m256d(a2);
            }
            if (L <= 0.0) L = 1e-300;
            double wp = static_cast<double>(weights[pat]);
            int32_t sc = sc0[pat] + sc1[pat];
            double invL = 1.0 / L;
            double r1 = dL * invL;
            sl += wp * (std::log(L) - static_cast<double>(sc) * kLogScaleStep);
            sd1 += wp * r1;
            sd2 += wp * (d2L * invL - r1 * r1);
        }
        l_lnL[tid] = sl;
        l_d1[tid] = sd1;
        l_d2[tid] = sd2;
    }
    double sl = 0.0, sd1 = 0.0, sd2 = 0.0;
    for (int t = 0; t < run_t; ++t) { sl += l_lnL[t]; sd1 += l_d1[t]; sd2 += l_d2[t]; }
    out_lnL = sl; out_d1 = sd1; out_d2 = sd2;
}
#endif

inline void f81_apply(const double* __restrict pi, double e, double om_e, int S,
                      const double* __restrict c, double* __restrict out) {
    double dot = 0.0;
    for (int j = 0; j < S; ++j) dot += pi[j] * c[j];
    const double shift = om_e * dot;
    for (int i = 0; i < S; ++i) out[i] = e * c[i] + shift;
}

inline void matvec_S(const double* __restrict P, int S, const double* __restrict c, double* __restrict out) {
    if (S == 4) {
        out[0] = P[0] * c[0] + P[1] * c[1] + P[2] * c[2] + P[3] * c[3];
        out[1] = P[4] * c[0] + P[5] * c[1] + P[6] * c[2] + P[7] * c[3];
        out[2] = P[8] * c[0] + P[9] * c[1] + P[10] * c[2] + P[11] * c[3];
        out[3] = P[12] * c[0] + P[13] * c[1] + P[14] * c[2] + P[15] * c[3];
        return;
    }
    for (int i = 0; i < S; ++i) {
        const double* prow = P + i * S;
        double sum = 0.0;
        for (int j = 0; j < S; ++j) sum += prow[j] * c[j];
        out[i] = sum;
    }
}

inline void rescale_pattern(double* buf, size_t len, int32_t& sc) {
    double mx = 0.0;
    for (size_t i = 0; i < len; ++i) {
        if (buf[i] > mx) mx = buf[i];
    }
    if (mx > 0.0 && mx < kScaleThresh) {
        while (mx < kScaleThresh) {
            for (size_t i = 0; i < len; ++i) buf[i] *= kScaleStep;
            mx *= kScaleStep;
            sc += 1;
        }
    } else if (mx > 0x1p64) {
        while (mx > 0x1p64) {
            for (size_t i = 0; i < len; ++i) buf[i] *= kScaleInvStep;
            mx *= kScaleInvStep;
            sc -= 1;
        }
    }
}

}  // namespace

LikelihoodEngine::LikelihoodEngine(const Alignment& aln, UnrootedTree& tree,
                                   const PartitionModel& model, int threads)
    : aln_(aln), tree_(tree), model_(model), threads_(std::max(1, threads)) {
    S_ = aln_.n_states;
    n_pat_ = aln_.n_patterns;
    n_parts_ = std::max<size_t>(1, aln_.partitions.size());

    const_state_.assign(n_pat_, -1);
    const uint8_t unk = aln_.unknown_code();
    for (size_t p = 0; p < n_pat_; ++p) {
        if (!aln_.pat_is_const[p]) continue;
        int8_t st = -1;
        for (size_t u = 0; u < aln_.n_taxa; ++u) {
            uint8_t c = aln_.data[u * n_pat_ + p];
            if (c != unk) {
                st = static_cast<int8_t>(c);
                break;
            }
        }
        const_state_[p] = st;
    }

    sync_model_dims();
}

void LikelihoodEngine::set_threads(int threads) {
    threads_ = std::max(1, threads);
    thr_lnL_.assign(threads_, 0.0);
    thr_d1_.assign(threads_, 0.0);
    thr_d2_.assign(threads_, 0.0);
}

void LikelihoodEngine::sync_model_dims() {
    K_ = model_.models.empty() ? 1 : model_.models[0].n_cats;
    pat_stride_ = static_cast<size_t>(K_) * static_cast<size_t>(S_);
    node_stride_ = n_pat_ * pat_stride_;
    n_int_ = static_cast<size_t>(std::max(0, tree_.n_taxa - 2));
    clv_dir_.assign(n_parts_ * n_int_, -1);
    clv_buf_.assign(n_int_ * node_stride_, 0.0);
    scale_buf_.assign(n_int_ * n_pat_, 0);
    tmp_u_.assign(node_stride_, 0.0);
    tmp_v_.assign(node_stride_, 0.0);
    tmp_parent_.assign(node_stride_, 0.0);
    spr_x_.assign(node_stride_, 0.0);
    spr_px_.assign(node_stride_, 0.0);
    sc_u_.assign(n_pat_, 0);
    sc_v_.assign(n_pat_, 0);
    sc_parent_.assign(n_pat_, 0);
    sc_x_.assign(n_pat_, 0);
    sc_px_.assign(n_pat_, 0);
    spr_stack_.clear();
    spr_sc_stack_.clear();
    thr_lnL_.assign(threads_, 0.0);
    thr_d1_.assign(threads_, 0.0);
    thr_d2_.assign(threads_, 0.0);
}

void LikelihoodEngine::invalidate_all() {
    std::fill(clv_dir_.begin(), clv_dir_.end(), -1);
}

void LikelihoodEngine::invalidate_part(size_t p_idx) {
    if (p_idx >= n_parts_) return;
    std::fill(clv_dir_.begin() + p_idx * n_int_, clv_dir_.begin() + (p_idx + 1) * n_int_, -1);
}

void LikelihoodEngine::invalidate_directed(int start_node, int from_neighbor) {
    if (start_node < tree_.n_taxa) return;
    for (size_t p = 0; p < n_parts_; ++p) {
        int8_t* pdir = clv_dir_.data() + p * n_int_;
        int cur = start_node;
        int prev = from_neighbor;
        while (cur >= tree_.n_taxa) {
            int idx = cur - tree_.n_taxa;
            int8_t dir = pdir[idx];
            if (dir < 0) break;
            int nxt = tree_.nbr[cur][dir];
            if (nxt == prev) break;
            pdir[idx] = -1;
            prev = cur;
            cur = nxt;
        }
    }
}

void LikelihoodEngine::invalidate_edge(int u, int v) {
    invalidate_directed(u, v);
    invalidate_directed(v, u);
}

void LikelihoodEngine::invalidate_around(int u) {
    if (u < tree_.n_taxa) return;
    for (size_t p = 0; p < n_parts_; ++p) {
        clv_dir_[p * n_int_ + static_cast<size_t>(u - tree_.n_taxa)] = -1;
    }
    for (int k = 0; k < 3; ++k) {
        int v = tree_.nbr[u][k];
        if (v >= tree_.n_taxa) invalidate_directed(v, u);
    }
}

void LikelihoodEngine::ensure_spr_stack_depth(size_t depth) {
    while (spr_stack_.size() <= depth) {
        spr_stack_.emplace_back(node_stride_, 0.0);
        spr_sc_stack_.emplace_back(n_pat_, 0);
    }
}

void LikelihoodEngine::combine_part(size_t p_idx,
                                    const double* buf0, const int32_t* sc0, int leaf0, double t0,
                                    const double* buf1, const int32_t* sc1, int leaf1, double t1,
                                    double* out_buf, int32_t* out_sc) const {
    const auto& part = aln_.partitions[p_idx];
    const auto& mod = model_.models[p_idx];
    const size_t pat_lo = part.pat_start;
    const size_t pat_hi = part.pat_end;
    if (pat_lo >= pat_hi) return;

    const uint8_t* data0 = (leaf0 >= 0) ? (aln_.data.data() + static_cast<size_t>(leaf0) * n_pat_) : nullptr;
    const uint8_t* data1 = (leaf1 >= 0) ? (aln_.data.data() + static_cast<size_t>(leaf1) * n_pat_) : nullptr;
    const size_t n_codes = (S_ == 4) ? 16 : 24;
    const int K = K_;
    const int S = S_;
#if ARBORML_HAS_X86_SIMD
    const bool use_avx2 = cpu_supports_avx2_fma();
#endif

    double P0[8 * 400], P1[8 * 400];
    double leafP0[8 * 24 * 20], leafP1[8 * 24 * 20];
    double e0[8], om0[8], e1[8], om1[8];
    const double inv_var = (mod.pinv > 0.0 && mod.pinv < 0.99) ? (1.0 / (1.0 - mod.pinv)) : 1.0;

    for (int k = 0; k < K; ++k) {
        if (leaf0 >= 0) {
            mod.build_leaf_P(t0, k, leafP0 + static_cast<size_t>(k) * n_codes * S);
        } else if (mod.is_f81) {
            double rk = mod.cat_rates[k] * mod.rate_mult * inv_var;
            e0[k] = std::exp(-mod.f81_mu * t0 * rk);
            om0[k] = 1.0 - e0[k];
        } else {
            mod.build_P(t0, k, P0 + static_cast<size_t>(k) * S * S);
        }

        if (leaf1 >= 0) {
            mod.build_leaf_P(t1, k, leafP1 + static_cast<size_t>(k) * n_codes * S);
        } else if (mod.is_f81) {
            double rk = mod.cat_rates[k] * mod.rate_mult * inv_var;
            e1[k] = std::exp(-mod.f81_mu * t1 * rk);
            om1[k] = 1.0 - e1[k];
        } else {
            mod.build_P(t1, k, P1 + static_cast<size_t>(k) * S * S);
        }
    }

    const size_t n_p = pat_hi - pat_lo;
    const int run_t = (n_p * pat_stride_ * static_cast<size_t>(S) >= 262144ULL && threads_ > 1) ? threads_ : 1;

#if ARBORML_HAS_X86_SIMD
    if (use_avx2 && S == 4 && K == 4 && !mod.is_f81 && run_t == 1) {
        if (leaf0 < 0 && leaf1 < 0) {
            combine_dna_g4_int_int_avx2(pat_lo, pat_hi, P0, P1, buf0, sc0, buf1, sc1, out_buf, out_sc);
            return;
        }
        if (leaf0 < 0 && leaf1 >= 0) {
            combine_dna_g4_int_leaf_avx2(pat_lo, pat_hi, P0, leafP1, buf0, sc0, data1, out_buf, out_sc);
            return;
        }
        if (leaf0 >= 0 && leaf1 < 0) {
            combine_dna_g4_int_leaf_avx2(pat_lo, pat_hi, P1, leafP0, buf1, sc1, data0, out_buf, out_sc);
            return;
        }
        combine_dna_g4_leaf_leaf_avx2(pat_lo, pat_hi, leafP0, leafP1, data0, data1, out_buf, out_sc);
        return;
    }
    if (use_avx2 && S == 20 && !mod.is_f81) {
        combine_prot20_avx2(pat_lo, pat_hi, K, run_t, P0, P1, leafP0, leafP1,
                            buf0, sc0, buf1, sc1, data0, data1, out_buf, out_sc);
        return;
    }
#endif

    const double* pi = mod.pi.data();
    #pragma omp parallel for num_threads(run_t) schedule(static) if(run_t > 1)
    for (size_t pat = pat_lo; pat < pat_hi; ++pat) {
        double* dst = out_buf + pat * pat_stride_;
        int32_t sc = (leaf0 >= 0 ? 0 : sc0[pat]) + (leaf1 >= 0 ? 0 : sc1[pat]);

        if (S == 4) {
            const uint8_t c0_code = data0 ? data0[pat] : 0;
            const uint8_t c1_code = data1 ? data1[pat] : 0;
            for (int k = 0; k < K; ++k) {
                double v0[4], v1[4];
                if (leaf0 >= 0) {
                    const double* lp = leafP0 + (static_cast<size_t>(k) * 16 + c0_code) * 4;
                    v0[0] = lp[0]; v0[1] = lp[1]; v0[2] = lp[2]; v0[3] = lp[3];
                } else if (mod.is_f81) {
                    f81_apply(pi, e0[k], om0[k], 4, buf0 + pat * pat_stride_ + k * 4, v0);
                } else {
                    matvec_S(P0 + k * 16, 4, buf0 + pat * pat_stride_ + k * 4, v0);
                }
                if (leaf1 >= 0) {
                    const double* lp = leafP1 + (static_cast<size_t>(k) * 16 + c1_code) * 4;
                    v1[0] = lp[0]; v1[1] = lp[1]; v1[2] = lp[2]; v1[3] = lp[3];
                } else if (mod.is_f81) {
                    f81_apply(pi, e1[k], om1[k], 4, buf1 + pat * pat_stride_ + k * 4, v1);
                } else {
                    matvec_S(P1 + k * 16, 4, buf1 + pat * pat_stride_ + k * 4, v1);
                }
                double* dk = dst + k * 4;
                dk[0] = v0[0] * v1[0];
                dk[1] = v0[1] * v1[1];
                dk[2] = v0[2] * v1[2];
                dk[3] = v0[3] * v1[3];
            }
        } else {
            const uint8_t c0_code = data0 ? data0[pat] : 0;
            const uint8_t c1_code = data1 ? data1[pat] : 0;
            double v0[20], v1[20];
            for (int k = 0; k < K; ++k) {
                const double* src0;
                const double* src1;
                if (leaf0 >= 0) {
                    src0 = leafP0 + (static_cast<size_t>(k) * 24 + c0_code) * 20;
                } else if (mod.is_f81) {
                    f81_apply(pi, e0[k], om0[k], 20, buf0 + pat * pat_stride_ + k * 20, v0);
                    src0 = v0;
                } else {
                    matvec_S(P0 + k * 400, 20, buf0 + pat * pat_stride_ + k * 20, v0);
                    src0 = v0;
                }
                if (leaf1 >= 0) {
                    src1 = leafP1 + (static_cast<size_t>(k) * 24 + c1_code) * 20;
                } else if (mod.is_f81) {
                    f81_apply(pi, e1[k], om1[k], 20, buf1 + pat * pat_stride_ + k * 20, v1);
                    src1 = v1;
                } else {
                    matvec_S(P1 + k * 400, 20, buf1 + pat * pat_stride_ + k * 20, v1);
                    src1 = v1;
                }
                double* dk = dst + k * 20;
                for (int s = 0; s < 20; ++s) dk[s] = src0[s] * src1[s];
            }
        }
        rescale_pattern(dst, pat_stride_, sc);
        out_sc[pat] = sc;
    }
}

void LikelihoodEngine::combine_buffers(const double* buf0, const int32_t* sc0, int leaf0, double t0,
                                       const double* buf1, const int32_t* sc1, int leaf1, double t1,
                                       double* out_buf, int32_t* out_sc) const {
    for (size_t p_idx = 0; p_idx < aln_.partitions.size(); ++p_idx) {
        combine_part(p_idx, buf0, sc0, leaf0, t0, buf1, sc1, leaf1, t1, out_buf, out_sc);
    }
}

void LikelihoodEngine::compute_clv_into(int c0, double t0, int c1, double t1,
                                        const double* buf0, const int32_t* sc0,
                                        const double* buf1, const int32_t* sc1,
                                        double* out_buf, int32_t* out_sc) const {
    combine_buffers(buf0, sc0, (c0 < tree_.n_taxa) ? c0 : -1, t0,
                    buf1, sc1, (c1 < tree_.n_taxa) ? c1 : -1, t1,
                    out_buf, out_sc);
}

void LikelihoodEngine::compute_clv_part_into(int c0, double t0, int c1, double t1,
                                             const double* buf0, const int32_t* sc0,
                                             const double* buf1, const int32_t* sc1,
                                             size_t p_idx, double* out_buf, int32_t* out_sc) const {
    combine_part(p_idx, buf0, sc0, (c0 < tree_.n_taxa) ? c0 : -1, t0,
                 buf1, sc1, (c1 < tree_.n_taxa) ? c1 : -1, t1,
                 out_buf, out_sc);
}

double LikelihoodEngine::fused_spr_score(const double* buf0, const int32_t* sc0, double t0,
                                         const double* buf1, const int32_t* sc1, int leaf1, double t1,
                                         const double* px_buf, const int32_t* px_sc, int leaf_x, double t_xp) const {
    const int K = K_;
    const int S = S_;
    const size_t n_codes = (S == 4) ? 16 : 24;
    const uint8_t* data1 = (leaf1 >= 0) ? (aln_.data.data() + static_cast<size_t>(leaf1) * n_pat_) : nullptr;
    const uint8_t* data_x = (leaf_x >= 0) ? (aln_.data.data() + static_cast<size_t>(leaf_x) * n_pat_) : nullptr;
    const uint32_t* weights = aln_.weights.data();
#if ARBORML_HAS_X86_SIMD
    const bool use_avx2 = cpu_supports_avx2_fma();
#endif

    double total_lnL = 0.0;
    for (size_t p_idx = 0; p_idx < aln_.partitions.size(); ++p_idx) {
        const auto& part = aln_.partitions[p_idx];
        const auto& mod = model_.models[p_idx];
        const size_t pat_lo = part.pat_start;
        const size_t pat_hi = part.pat_end;
        if (pat_lo >= pat_hi) continue;

        double P0[8 * 400], P1[8 * 400];
        double leafP1[8 * 24 * 20], leaf_px[8 * 24 * 20];
        double e0[8], om0[8], e1[8], om1[8];
        const double inv_var = (mod.pinv > 0.0 && mod.pinv < 0.99) ? (1.0 / (1.0 - mod.pinv)) : 1.0;
        const double* pi = mod.pi.data();
        const double* cw = mod.cat_weights.data();

        for (int k = 0; k < K; ++k) {
            if (mod.is_f81) {
                double rk = mod.cat_rates[k] * mod.rate_mult * inv_var;
                e0[k] = std::exp(-mod.f81_mu * t0 * rk);
                om0[k] = 1.0 - e0[k];
                if (leaf1 < 0) {
                    e1[k] = std::exp(-mod.f81_mu * t1 * rk);
                    om1[k] = 1.0 - e1[k];
                }
            } else {
                mod.build_P(t0, k, P0 + static_cast<size_t>(k) * S * S);
                if (leaf1 < 0) mod.build_P(t1, k, P1 + static_cast<size_t>(k) * S * S);
            }
            if (leaf1 >= 0) mod.build_leaf_P(t1, k, leafP1 + static_cast<size_t>(k) * n_codes * S);
            if (leaf_x >= 0) {
                double* lp = leaf_px + static_cast<size_t>(k) * n_codes * S;
                mod.build_leaf_P(t_xp, k, lp);
                for (size_t c = 0; c < n_codes; ++c) {
                    for (int s = 0; s < S; ++s) lp[c * S + s] *= pi[s];
                }
            }
        }

        const size_t n_p = pat_hi - pat_lo;
        const int run_t = (n_p * pat_stride_ * static_cast<size_t>(S) >= 262144ULL && threads_ > 1) ? threads_ : 1;

#if ARBORML_HAS_X86_SIMD
        if (use_avx2 && S == 4 && K == 4 && !mod.is_f81 && mod.pinv <= 0.0) {
            total_lnL += fused_spr_dna_g4_avx2(pat_lo, pat_hi, P0, P1, leafP1, leaf_px,
                                               buf0, sc0, buf1, sc1, data1, px_buf, px_sc, data_x,
                                               cw, weights);
            continue;
        }
        if (use_avx2 && S == 20 && !mod.is_f81 && mod.pinv <= 0.0) {
            total_lnL += fused_spr_prot20_avx2(pat_lo, pat_hi, K, run_t, P0, P1, leafP1, leaf_px,
                                               buf0, sc0, buf1, sc1, data1, px_buf, px_sc, data_x,
                                               cw, weights);
            continue;
        }
#endif

        const double pinv = mod.pinv;
        const double one_m_pinv = 1.0 - pinv;
        std::vector<double> loc_lnL(run_t, 0.0);

        #pragma omp parallel num_threads(run_t) if(run_t > 1)
        {
            int tid = (run_t > 1) ? omp_get_thread_num() : 0;
            size_t chunk = (n_p + run_t - 1) / run_t;
            size_t s_lo = pat_lo + static_cast<size_t>(tid) * chunk;
            size_t s_hi = std::min(pat_hi, s_lo + chunk);
            double sl = 0.0;
            double v0[20], v1[20];
            for (size_t pat = s_lo; pat < s_hi; ++pat) {
                int32_t sc = sc0[pat] + (leaf1 >= 0 ? 0 : sc1[pat]) + (leaf_x >= 0 ? 0 : px_sc[pat]);
                double L = 0.0;
                const size_t code1 = data1 ? data1[pat] : 0;
                const size_t codex = data_x ? data_x[pat] : 0;
                for (int k = 0; k < K; ++k) {
                    if (mod.is_f81) {
                        f81_apply(pi, e0[k], om0[k], S, buf0 + pat * pat_stride_ + k * S, v0);
                    } else {
                        matvec_S(P0 + static_cast<size_t>(k) * S * S, S, buf0 + pat * pat_stride_ + k * S, v0);
                    }
                    const double* p1;
                    if (leaf1 >= 0) {
                        p1 = leafP1 + (static_cast<size_t>(k) * n_codes + code1) * S;
                    } else if (mod.is_f81) {
                        f81_apply(pi, e1[k], om1[k], S, buf1 + pat * pat_stride_ + k * S, v1);
                        p1 = v1;
                    } else {
                        matvec_S(P1 + static_cast<size_t>(k) * S * S, S, buf1 + pat * pat_stride_ + k * S, v1);
                        p1 = v1;
                    }
                    const double* px = (leaf_x >= 0)
                                           ? (leaf_px + (static_cast<size_t>(k) * n_codes + codex) * S)
                                           : (px_buf + pat * pat_stride_ + k * S);
                    double lk = 0.0;
                    for (int s = 0; s < S; ++s) lk += v0[s] * p1[s] * px[s];
                    L += cw[k] * lk;
                }
                double log_shift = static_cast<double>(sc) * (-kLogScaleStep);
                if (pinv > 0.0) {
                    L *= one_m_pinv;
                    int8_t cs = const_state_[pat];
                    if (cs >= 0) {
                        double p_term = pinv * pi[cs];
                        if (sc == 0) {
                            L += p_term;
                        } else {
                            double log_var = (L > 0.0) ? (std::log(L) + log_shift) : -1e300;
                            double log_inv = std::log(p_term);
                            if (log_inv > log_var + 40.0) {
                                sl += static_cast<double>(weights[pat]) * log_inv;
                                continue;
                            } else if (log_var <= log_inv + 40.0) {
                                L *= (1.0 + std::exp(log_inv - log_var));
                            }
                        }
                    }
                }
                if (L <= 0.0) L = 1e-300;
                sl += static_cast<double>(weights[pat]) * (std::log(L) + log_shift);
            }
            loc_lnL[tid] = sl;
        }
        for (int t = 0; t < run_t; ++t) total_lnL += loc_lnL[t];
    }
    return total_lnL;
}

void LikelihoodEngine::ensure_clv_range(int u, int target_v, size_t p_lo, size_t p_hi) {
    if (u < tree_.n_taxa) return;
    int tslot = tree_.find_slot(u, target_v);
    for (size_t p = p_lo; p < p_hi; ++p) {
        int8_t* pdir = clv_dir_.data() + p * n_int_;
        if (pdir[u - tree_.n_taxa] == tslot) continue;

        struct Frame {
            int node;
            int target;
            int slot;
            bool expanded;
        };
        std::vector<Frame> st;
        st.reserve(64);
        st.push_back(Frame{u, target_v, tslot, false});

        while (!st.empty()) {
            Frame& f = st.back();
            if (pdir[f.node - tree_.n_taxa] == f.slot) {
                st.pop_back();
                continue;
            }
            int c0 = -1, c1 = -1;
            double t0 = 0.0, t1 = 0.0;
            for (int k = 0; k < 3; ++k) {
                if (k == f.slot) continue;
                if (c0 < 0) { c0 = tree_.nbr[f.node][k]; t0 = tree_.blen[f.node][k]; }
                else { c1 = tree_.nbr[f.node][k]; t1 = tree_.blen[f.node][k]; }
            }
            if (!f.expanded) {
                f.expanded = true;
                if (c1 >= tree_.n_taxa) {
                    int s1 = tree_.find_slot(c1, f.node);
                    if (pdir[c1 - tree_.n_taxa] != s1) st.push_back(Frame{c1, f.node, s1, false});
                }
                if (c0 >= tree_.n_taxa) {
                    int s0 = tree_.find_slot(c0, f.node);
                    if (pdir[c0 - tree_.n_taxa] != s0) st.push_back(Frame{c0, f.node, s0, false});
                }
                continue;
            }
            const double* b0 = (c0 >= tree_.n_taxa) ? node_clv(c0) : nullptr;
            const int32_t* sc0 = (c0 >= tree_.n_taxa) ? node_scale(c0) : nullptr;
            const double* b1 = (c1 >= tree_.n_taxa) ? node_clv(c1) : nullptr;
            const int32_t* sc1 = (c1 >= tree_.n_taxa) ? node_scale(c1) : nullptr;
            compute_clv_part_into(c0, t0, c1, t1, b0, sc0, b1, sc1, p, node_clv_mut(f.node), node_scale_mut(f.node));
            pdir[f.node - tree_.n_taxa] = static_cast<int8_t>(f.slot);
            st.pop_back();
        }
    }
}

void LikelihoodEngine::ensure_clv(int u, int target_v) {
    ensure_clv_range(u, target_v, 0, n_parts_);
}

void LikelihoodEngine::edge_derivs_buffers(const double* buf0, const int32_t* sc0, int leaf0,
                                           const double* buf1, const int32_t* sc1, int leaf1,
                                           double t, size_t p_lo, size_t p_hi,
                                           double& out_lnL, double& out_d1, double& out_d2) const {
    const int K = K_;
    const int S = S_;
    const size_t n_codes = (S == 4) ? 16 : 24;
    const uint8_t* data0 = (leaf0 >= 0) ? (aln_.data.data() + static_cast<size_t>(leaf0) * n_pat_) : nullptr;
    const uint8_t* data1 = (leaf1 >= 0) ? (aln_.data.data() + static_cast<size_t>(leaf1) * n_pat_) : nullptr;
    const uint32_t* weights = aln_.weights.data();
#if ARBORML_HAS_X86_SIMD
    const bool use_avx2 = cpu_supports_avx2_fma();
#endif

    double total_lnL = 0.0, total_d1 = 0.0, total_d2 = 0.0;

    for (size_t p_idx = p_lo; p_idx < p_hi; ++p_idx) {
        const auto& part = aln_.partitions[p_idx];
        const auto& mod = model_.models[p_idx];
        const size_t pat_lo = part.pat_start;
        const size_t pat_hi = part.pat_end;
        if (pat_lo >= pat_hi) continue;

        double P[8 * 400], dP[8 * 400], d2P[8 * 400];
        double leafP[8 * 24 * 20], leafdP[8 * 24 * 20], leafd2P[8 * 24 * 20];
        double e[8], om_e[8], c1[8], c2[8];
        const double inv_var = (mod.pinv > 0.0 && mod.pinv < 0.99) ? (1.0 / (1.0 - mod.pinv)) : 1.0;

        for (int k = 0; k < K; ++k) {
            if (leaf0 >= 0 || leaf1 >= 0) {
                mod.build_leaf_P(t, k,
                                 leafP + static_cast<size_t>(k) * n_codes * S,
                                 leafdP + static_cast<size_t>(k) * n_codes * S,
                                 leafd2P + static_cast<size_t>(k) * n_codes * S);
            } else if (mod.is_f81) {
                double rk = mod.cat_rates[k] * mod.rate_mult * inv_var;
                e[k] = std::exp(-mod.f81_mu * t * rk);
                om_e[k] = 1.0 - e[k];
                c1[k] = -mod.f81_mu * rk * e[k];
                c2[k] = mod.f81_mu * mod.f81_mu * rk * rk * e[k];
            } else {
                mod.build_P(t, k,
                            P + static_cast<size_t>(k) * S * S,
                            dP + static_cast<size_t>(k) * S * S,
                            d2P + static_cast<size_t>(k) * S * S);
            }
        }

        const double* pi = mod.pi.data();
        const double* cw = mod.cat_weights.data();
        const double pinv = mod.pinv;
        const double one_m_pinv = 1.0 - pinv;
        const size_t n_p = pat_hi - pat_lo;
        const int run_t = (n_p * pat_stride_ * static_cast<size_t>(S) >= 262144ULL && threads_ > 1) ? threads_ : 1;

#if ARBORML_HAS_X86_SIMD
        if (use_avx2 && S == 4 && K == 4 && !mod.is_f81 && pinv <= 0.0 && run_t == 1) {
            double sl = 0.0, sd1 = 0.0, sd2 = 0.0;
            if (leaf0 < 0 && leaf1 < 0) {
                edge_derivs_dna_g4_int_int_avx2(pat_lo, pat_hi, P, dP, d2P, pi, cw, buf0, sc0, buf1, sc1, weights, sl, sd1, sd2);
                total_lnL += sl; total_d1 += sd1; total_d2 += sd2;
                continue;
            }
            if (leaf0 < 0 && leaf1 >= 0) {
                edge_derivs_dna_g4_int_leaf_avx2(pat_lo, pat_hi, leafP, leafdP, leafd2P, pi, cw, buf0, sc0, data1, weights, sl, sd1, sd2);
                total_lnL += sl; total_d1 += sd1; total_d2 += sd2;
                continue;
            }
            if (leaf0 >= 0 && leaf1 < 0) {
                edge_derivs_dna_g4_int_leaf_avx2(pat_lo, pat_hi, leafP, leafdP, leafd2P, pi, cw, buf1, sc1, data0, weights, sl, sd1, sd2);
                total_lnL += sl; total_d1 += sd1; total_d2 += sd2;
                continue;
            }
        }
        if (use_avx2 && S == 20 && !mod.is_f81 && pinv <= 0.0 && leaf0 < 0 && leaf1 < 0) {
            double sl = 0.0, sd1 = 0.0, sd2 = 0.0;
            edge_derivs_prot20_int_int_avx2(pat_lo, pat_hi, K, run_t, P, dP, d2P, pi, cw, buf0, sc0, buf1, sc1, weights, sl, sd1, sd2);
            total_lnL += sl; total_d1 += sd1; total_d2 += sd2;
            continue;
        }
#endif

        std::vector<double> local_lnL(run_t, 0.0), local_d1(run_t, 0.0), local_d2(run_t, 0.0);

        #pragma omp parallel num_threads(run_t) if(run_t > 1)
        {
            int tid = (run_t > 1) ? omp_get_thread_num() : 0;
            size_t chunk = (n_p + run_t - 1) / run_t;
            size_t s_lo = pat_lo + static_cast<size_t>(tid) * chunk;
            size_t s_hi = std::min(pat_hi, s_lo + chunk);
            double sl = 0.0, sd1 = 0.0, sd2 = 0.0;

            for (size_t pat = s_lo; pat < s_hi; ++pat) {
                int32_t sc = (leaf0 >= 0 ? 0 : sc0[pat]) + (leaf1 >= 0 ? 0 : sc1[pat]);
                double L_var = 0.0, dL_var = 0.0, d2L_var = 0.0;

                if (leaf1 >= 0 && leaf0 < 0) {
                    const uint8_t code = data1[pat];
                    for (int k = 0; k < K; ++k) {
                        const double* u0 = buf0 + pat * pat_stride_ + k * S;
                        const double* lp = leafP + (static_cast<size_t>(k) * n_codes + code) * S;
                        const double* ldp = leafdP + (static_cast<size_t>(k) * n_codes + code) * S;
                        const double* ld2p = leafd2P + (static_cast<size_t>(k) * n_codes + code) * S;
                        double lk = 0.0, dlk = 0.0, d2lk = 0.0;
                        for (int s = 0; s < S; ++s) {
                            double piv = pi[s] * u0[s];
                            lk += piv * lp[s];
                            dlk += piv * ldp[s];
                            d2lk += piv * ld2p[s];
                        }
                        double wk = cw[k];
                        L_var += wk * lk;
                        dL_var += wk * dlk;
                        d2L_var += wk * d2lk;
                    }
                } else if (leaf0 >= 0 && leaf1 < 0) {
                    const uint8_t code = data0[pat];
                    for (int k = 0; k < K; ++k) {
                        const double* u1 = buf1 + pat * pat_stride_ + k * S;
                        const double* lp = leafP + (static_cast<size_t>(k) * n_codes + code) * S;
                        const double* ldp = leafdP + (static_cast<size_t>(k) * n_codes + code) * S;
                        const double* ld2p = leafd2P + (static_cast<size_t>(k) * n_codes + code) * S;
                        double lk = 0.0, dlk = 0.0, d2lk = 0.0;
                        for (int s = 0; s < S; ++s) {
                            double piv = pi[s] * u1[s];
                            lk += piv * lp[s];
                            dlk += piv * ldp[s];
                            d2lk += piv * ld2p[s];
                        }
                        double wk = cw[k];
                        L_var += wk * lk;
                        dL_var += wk * dlk;
                        d2L_var += wk * d2lk;
                    }
                } else if (leaf0 >= 0 && leaf1 >= 0) {
                    double v0[20];
                    aln_.fill_leaf_lik(data0[pat], v0);
                    const uint8_t code1 = data1[pat];
                    for (int k = 0; k < K; ++k) {
                        const double* lp = leafP + (static_cast<size_t>(k) * n_codes + code1) * S;
                        const double* ldp = leafdP + (static_cast<size_t>(k) * n_codes + code1) * S;
                        const double* ld2p = leafd2P + (static_cast<size_t>(k) * n_codes + code1) * S;
                        double lk = 0.0, dlk = 0.0, d2lk = 0.0;
                        for (int s = 0; s < S; ++s) {
                            double piv = pi[s] * v0[s];
                            lk += piv * lp[s];
                            dlk += piv * ldp[s];
                            d2lk += piv * ld2p[s];
                        }
                        double wk = cw[k];
                        L_var += wk * lk;
                        dL_var += wk * dlk;
                        d2L_var += wk * d2lk;
                    }
                } else {
                    for (int k = 0; k < K; ++k) {
                        const double* u0 = buf0 + pat * pat_stride_ + k * S;
                        const double* u1 = buf1 + pat * pat_stride_ + k * S;
                        double lk = 0.0, dlk = 0.0, d2lk = 0.0;
                        if (mod.is_f81) {
                            double dot0 = 0.0, dot1 = 0.0, dot01 = 0.0;
                            for (int s = 0; s < S; ++s) {
                                double p_u0 = pi[s] * u0[s];
                                dot0 += p_u0;
                                dot1 += pi[s] * u1[s];
                                dot01 += p_u0 * u1[s];
                            }
                            double d01 = dot0 * dot1;
                            lk = e[k] * dot01 + om_e[k] * d01;
                            dlk = c1[k] * (dot01 - d01);
                            d2lk = c2[k] * (dot01 - d01);
                        } else if (S == 4) {
                            const double* pk = P + k * 16;
                            const double* dpk = dP + k * 16;
                            const double* d2pk = d2P + k * 16;
                            for (int i = 0; i < 4; ++i) {
                                double w0 = pi[i] * u0[i];
                                const double* pr = pk + i * 4;
                                const double* dpr = dpk + i * 4;
                                const double* d2pr = d2pk + i * 4;
                                lk += w0 * (pr[0] * u1[0] + pr[1] * u1[1] + pr[2] * u1[2] + pr[3] * u1[3]);
                                dlk += w0 * (dpr[0] * u1[0] + dpr[1] * u1[1] + dpr[2] * u1[2] + dpr[3] * u1[3]);
                                d2lk += w0 * (d2pr[0] * u1[0] + d2pr[1] * u1[1] + d2pr[2] * u1[2] + d2pr[3] * u1[3]);
                            }
                        } else {
                            const double* pk = P + static_cast<size_t>(k) * S * S;
                            const double* dpk = dP + static_cast<size_t>(k) * S * S;
                            const double* d2pk = d2P + static_cast<size_t>(k) * S * S;
                            for (int i = 0; i < S; ++i) {
                                double w0 = pi[i] * u0[i];
                                const double* pr = pk + i * S;
                                const double* dpr = dpk + i * S;
                                const double* d2pr = d2pk + i * S;
                                double t0 = 0.0, t1 = 0.0, t2 = 0.0;
                                for (int j = 0; j < S; ++j) {
                                    double uj = u1[j];
                                    t0 += pr[j] * uj;
                                    t1 += dpr[j] * uj;
                                    t2 += d2pr[j] * uj;
                                }
                                lk += w0 * t0;
                                dlk += w0 * t1;
                                d2lk += w0 * t2;
                            }
                        }
                        double wk = cw[k];
                        L_var += wk * lk;
                        dL_var += wk * dlk;
                        d2L_var += wk * d2lk;
                    }
                }

                double wp = static_cast<double>(weights[pat]);
                double L_tot = L_var;
                double dL_tot = dL_var;
                double d2L_tot = d2L_var;
                double log_shift = static_cast<double>(sc) * (-kLogScaleStep);

                if (pinv > 0.0) {
                    L_tot *= one_m_pinv;
                    dL_tot *= one_m_pinv;
                    d2L_tot *= one_m_pinv;
                    int8_t cs = const_state_[pat];
                    if (cs >= 0) {
                        double p_term = pinv * pi[cs];
                        if (sc == 0) {
                            L_tot += p_term;
                        } else {
                            double log_var = (L_tot > 0.0) ? (std::log(L_tot) + log_shift) : -1e300;
                            double log_inv = std::log(p_term);
                            if (log_inv > log_var + 40.0) {
                                sl += wp * log_inv;
                                continue;
                            } else if (log_var <= log_inv + 40.0) {
                                L_tot *= (1.0 + std::exp(log_inv - log_var));
                            }
                        }
                    }
                }

                if (L_tot <= 0.0) L_tot = 1e-300;
                double inv_L = 1.0 / L_tot;
                double r1 = dL_tot * inv_L;
                double r2 = d2L_tot * inv_L - r1 * r1;
                sl += wp * (std::log(L_tot) + log_shift);
                sd1 += wp * r1;
                sd2 += wp * r2;
            }
            local_lnL[tid] = sl;
            local_d1[tid] = sd1;
            local_d2[tid] = sd2;
        }
        for (int t = 0; t < run_t; ++t) {
            total_lnL += local_lnL[t];
            total_d1 += local_d1[t];
            total_d2 += local_d2[t];
        }
    }

    out_lnL = total_lnL;
    out_d1 = total_d1;
    out_d2 = total_d2;
}

void LikelihoodEngine::edge_derivatives(int u, int v, double t, double& lnL, double& d1, double& d2) {
    if (u >= tree_.n_taxa) ensure_clv(u, v);
    if (v >= tree_.n_taxa) ensure_clv(v, u);
    const double* b0 = (u >= tree_.n_taxa) ? node_clv(u) : nullptr;
    const int32_t* sc0 = (u >= tree_.n_taxa) ? node_scale(u) : nullptr;
    const double* b1 = (v >= tree_.n_taxa) ? node_clv(v) : nullptr;
    const int32_t* sc1 = (v >= tree_.n_taxa) ? node_scale(v) : nullptr;
    edge_derivs_buffers(b0, sc0, (u < tree_.n_taxa) ? u : -1,
                        b1, sc1, (v < tree_.n_taxa) ? v : -1,
                        t, 0, aln_.partitions.size(), lnL, d1, d2);
}

void LikelihoodEngine::edge_derivatives_part(int u, int v, double t, size_t part_idx,
                                             double& lnL, double& d1, double& d2) {
    if (u >= tree_.n_taxa) ensure_clv_range(u, v, part_idx, part_idx + 1);
    if (v >= tree_.n_taxa) ensure_clv_range(v, u, part_idx, part_idx + 1);
    const double* b0 = (u >= tree_.n_taxa) ? node_clv(u) : nullptr;
    const int32_t* sc0 = (u >= tree_.n_taxa) ? node_scale(u) : nullptr;
    const double* b1 = (v >= tree_.n_taxa) ? node_clv(v) : nullptr;
    const int32_t* sc1 = (v >= tree_.n_taxa) ? node_scale(v) : nullptr;
    edge_derivs_buffers(b0, sc0, (u < tree_.n_taxa) ? u : -1,
                        b1, sc1, (v < tree_.n_taxa) ? v : -1,
                        t, part_idx, part_idx + 1, lnL, d1, d2);
}

double LikelihoodEngine::compute_lnL() {
    if (tree_.n_taxa < 2 || n_pat_ == 0) return 0.0;
    int u = (tree_.n_taxa >= 3) ? tree_.n_taxa : 0;
    int v = tree_.nbr[u][0];
    double lnL = 0.0, d1 = 0.0, d2 = 0.0;
    edge_derivatives(u, v, tree_.blen[u][0], lnL, d1, d2);
    return lnL;
}

double LikelihoodEngine::optimize_virtual_edge(const double* clv0, const int32_t* sc0,
                                               const double* clv1, const int32_t* sc1, int leaf_x,
                                               double t_init, double& t_out, double tol, int max_iter) {
    double t = std::clamp(t_init, kMinBlen, kMaxBlen);
    double lnL = 0.0, d1 = 0.0, d2 = 0.0;
    edge_derivs_buffers(clv0, sc0, -1, clv1, sc1, leaf_x, t, 0, aln_.partitions.size(), lnL, d1, d2);

    for (int iter = 0; iter < max_iter; ++iter) {
        if (std::fabs(d1) < 1e-4) break;
        if (t <= kMinBlen * 1.01 && d1 < 0.0) break;
        if (t >= kMaxBlen * 0.99 && d1 > 0.0) break;

        double step = 0.0;
        if (d2 < -1e-10) {
            step = -d1 / d2;
            double max_step = std::max(0.15, t * 2.0);
            step = std::clamp(step, -max_step, max_step);
        } else {
            step = (d1 > 0.0) ? std::max(0.05, t * 0.5) : -std::max(0.02, t * 0.4);
        }
        double t_new = std::clamp(t + step, kMinBlen, kMaxBlen);
        if (std::fabs(t_new - t) < tol * 0.1) break;

        double n_lnL = 0.0, n_d1 = 0.0, n_d2 = 0.0;
        edge_derivs_buffers(clv0, sc0, -1, clv1, sc1, leaf_x, t_new, 0, aln_.partitions.size(), n_lnL, n_d1, n_d2);
        int bt = 0;
        while (n_lnL < lnL - 1e-10 && bt < 8) {
            t_new = 0.5 * (t + t_new);
            if (std::fabs(t_new - t) < 1e-9) break;
            edge_derivs_buffers(clv0, sc0, -1, clv1, sc1, leaf_x, t_new, 0, aln_.partitions.size(), n_lnL, n_d1, n_d2);
            ++bt;
        }
        if (n_lnL > lnL) {
            double gain = n_lnL - lnL;
            double dt = std::fabs(t_new - t);
            t = t_new;
            lnL = n_lnL;
            d1 = n_d1;
            d2 = n_d2;
            if (gain < tol && dt < 1e-3) break;
        } else {
            break;
        }
    }
    t_out = t;
    return lnL;
}

double LikelihoodEngine::optimize_edge(int u, int v, double& t_out, double tol, int max_iter) {
    if (u >= tree_.n_taxa) ensure_clv(u, v);
    if (v >= tree_.n_taxa) ensure_clv(v, u);
    const double* b0 = (u >= tree_.n_taxa) ? node_clv(u) : nullptr;
    const int32_t* sc0 = (u >= tree_.n_taxa) ? node_scale(u) : nullptr;
    const double* b1 = (v >= tree_.n_taxa) ? node_clv(v) : nullptr;
    const int32_t* sc1 = (v >= tree_.n_taxa) ? node_scale(v) : nullptr;
    int leaf0 = (u < tree_.n_taxa) ? u : -1;
    int leaf1 = (v < tree_.n_taxa) ? v : -1;

    double t = std::clamp(tree_.get_blen(u, v), kMinBlen, kMaxBlen);
    double lnL = 0.0, d1 = 0.0, d2 = 0.0;
    edge_derivs_buffers(b0, sc0, leaf0, b1, sc1, leaf1, t, 0, aln_.partitions.size(), lnL, d1, d2);

    for (int iter = 0; iter < max_iter; ++iter) {
        if (std::fabs(d1) < 1e-4) break;
        if (t <= kMinBlen * 1.01 && d1 < 0.0) break;
        if (t >= kMaxBlen * 0.99 && d1 > 0.0) break;

        double step = 0.0;
        if (d2 < -1e-10) {
            step = -d1 / d2;
            double max_step = std::max(0.15, t * 2.0);
            step = std::clamp(step, -max_step, max_step);
        } else {
            step = (d1 > 0.0) ? std::max(0.05, t * 0.5) : -std::max(0.02, t * 0.4);
        }
        double t_new = std::clamp(t + step, kMinBlen, kMaxBlen);
        if (std::fabs(t_new - t) < 1e-8) break;

        double n_lnL = 0.0, n_d1 = 0.0, n_d2 = 0.0;
        edge_derivs_buffers(b0, sc0, leaf0, b1, sc1, leaf1, t_new, 0, aln_.partitions.size(), n_lnL, n_d1, n_d2);
        int bt = 0;
        while (n_lnL < lnL - 1e-10 && bt < 8) {
            t_new = 0.5 * (t + t_new);
            if (std::fabs(t_new - t) < 1e-9) break;
            edge_derivs_buffers(b0, sc0, leaf0, b1, sc1, leaf1, t_new, 0, aln_.partitions.size(), n_lnL, n_d1, n_d2);
            ++bt;
        }
        if (n_lnL > lnL) {
            double gain = n_lnL - lnL;
            double dt = std::fabs(t_new - t);
            t = t_new;
            lnL = n_lnL;
            d1 = n_d1;
            d2 = n_d2;
            if (gain < tol && dt < 5e-4) break;
        } else {
            break;
        }
    }

    if (t != tree_.get_blen(u, v)) {
        tree_.set_blen(u, v, t);
        invalidate_edge(u, v);
    }
    t_out = t;
    return lnL;
}

double LikelihoodEngine::optimize_all_branches(int max_rounds, double lnL_tol) {
    if (tree_.n_taxa < 3) return compute_lnL();
    double prev_lnL = compute_lnL();
    double cur_lnL = prev_lnL;

    std::vector<std::pair<int, int>> edges;
    edges.reserve(2 * tree_.n_taxa - 3);
    struct Frame { int u; int parent; };
    std::vector<Frame> st;
    st.push_back({tree_.n_taxa, -1});
    while (!st.empty()) {
        auto [u, p] = st.back();
        st.pop_back();
        if (u < tree_.n_taxa) continue;
        for (int k = 0; k < 3; ++k) {
            int v = tree_.nbr[u][k];
            if (v == p) continue;
            edges.emplace_back(u, v);
            st.push_back({v, u});
        }
    }

    for (int round = 0; round < max_rounds; ++round) {
        double t_opt = 0.0;
        for (const auto& [u, v] : edges) {
            cur_lnL = optimize_edge(u, v, t_opt, (round == 0) ? 1e-3 : 1e-4, (round == 0) ? 8 : 10);
        }
        if (cur_lnL - prev_lnL < lnL_tol) break;
        prev_lnL = cur_lnL;
    }
    return cur_lnL;
}

int LikelihoodEngine::eval_nni(int u, int v, double& out_best_lnL, double& out_best_t,
                               double min_gain, int max_iter) {
    int a = -1, b = -1, c = -1, d = -1;
    double ta = 0.0, tb = 0.0, tc = 0.0, td = 0.0;
    for (int k = 0; k < 3; ++k) {
        int nb = tree_.nbr[u][k];
        if (nb == v) continue;
        if (a < 0) { a = nb; ta = tree_.blen[u][k]; }
        else { b = nb; tb = tree_.blen[u][k]; }
    }
    for (int k = 0; k < 3; ++k) {
        int nb = tree_.nbr[v][k];
        if (nb == u) continue;
        if (c < 0) { c = nb; tc = tree_.blen[v][k]; }
        else { d = nb; td = tree_.blen[v][k]; }
    }
    double t_uv = tree_.get_blen(u, v);

    if (a >= tree_.n_taxa) ensure_clv(a, u);
    if (b >= tree_.n_taxa) ensure_clv(b, u);
    if (c >= tree_.n_taxa) ensure_clv(c, v);
    if (d >= tree_.n_taxa) ensure_clv(d, v);

    const double* ba = (a >= tree_.n_taxa) ? node_clv(a) : nullptr;
    const int32_t* sa = (a >= tree_.n_taxa) ? node_scale(a) : nullptr;
    const double* bb = (b >= tree_.n_taxa) ? node_clv(b) : nullptr;
    const int32_t* sb = (b >= tree_.n_taxa) ? node_scale(b) : nullptr;
    const double* bc = (c >= tree_.n_taxa) ? node_clv(c) : nullptr;
    const int32_t* sc = (c >= tree_.n_taxa) ? node_scale(c) : nullptr;
    const double* bd = (d >= tree_.n_taxa) ? node_clv(d) : nullptr;
    const int32_t* sd = (d >= tree_.n_taxa) ? node_scale(d) : nullptr;

    ensure_clv(u, v);
    ensure_clv(v, u);
    double cur_lnL = 0.0, d1 = 0.0, d2 = 0.0;
    edge_derivs_buffers(node_clv(u), node_scale(u), -1, node_clv(v), node_scale(v), -1,
                        t_uv, 0, aln_.partitions.size(), cur_lnL, d1, d2);

    out_best_lnL = cur_lnL;
    out_best_t = t_uv;
    int best_cfg = 0;

    compute_clv_into(a, ta, c, tc, ba, sa, bc, sc, tmp_u_.data(), sc_u_.data());
    compute_clv_into(b, tb, d, td, bb, sb, bd, sd, tmp_v_.data(), sc_v_.data());
    double t1 = t_uv;
    double l1 = optimize_virtual_edge(tmp_u_.data(), sc_u_.data(), tmp_v_.data(), sc_v_.data(), -1,
                                      std::max(0.005, t_uv), t1, 1e-3, max_iter);
    if (l1 > out_best_lnL + min_gain) {
        out_best_lnL = l1;
        out_best_t = t1;
        best_cfg = 1;
    }

    compute_clv_into(a, ta, d, td, ba, sa, bd, sd, tmp_u_.data(), sc_u_.data());
    compute_clv_into(b, tb, c, tc, bb, sb, bc, sc, tmp_v_.data(), sc_v_.data());
    double t2 = t_uv;
    double l2 = optimize_virtual_edge(tmp_u_.data(), sc_u_.data(), tmp_v_.data(), sc_v_.data(), -1,
                                      std::max(0.005, t_uv), t2, 1e-3, max_iter);
    if (l2 > out_best_lnL + min_gain && l2 > l1) {
        out_best_lnL = l2;
        out_best_t = t2;
        best_cfg = 2;
    }

    return best_cfg;
}

void LikelihoodEngine::apply_nni(int u, int v, int config, double new_t_uv) {
    if (config == 0) return;
    int su_v = tree_.find_slot(u, v);
    int sv_u = tree_.find_slot(v, u);
    int su_a = -1, su_b = -1, sv_c = -1, sv_d = -1;
    for (int k = 0; k < 3; ++k) {
        if (k == su_v) continue;
        if (su_a < 0) su_a = k;
        else su_b = k;
    }
    for (int k = 0; k < 3; ++k) {
        if (k == sv_u) continue;
        if (sv_c < 0) sv_c = k;
        else sv_d = k;
    }

    int b = tree_.nbr[u][su_b];
    int sb_u = tree_.slot[u][su_b];
    double tb = tree_.blen[u][su_b];

    int target_slot_v = (config == 1) ? sv_c : sv_d;
    int w = tree_.nbr[v][target_slot_v];
    int sw_v = tree_.slot[v][target_slot_v];
    double tw = tree_.blen[v][target_slot_v];

    tree_.connect(u, su_b, w, sw_v, tw);
    tree_.connect(v, target_slot_v, b, sb_u, tb);
    tree_.set_blen(u, v, std::clamp(new_t_uv, kMinBlen, kMaxBlen));

    invalidate_around(u);
    invalidate_around(v);
}

bool LikelihoodEngine::spr_prune_and_search(int x, int p, int max_radius, double& cur_lnL,
                                            int stage2_top_k, double min_gain) {
    if (p < tree_.n_taxa) return false;
    int sp_x = tree_.find_slot(p, x);
    int sp_a = -1, sp_b = -1;
    for (int k = 0; k < 3; ++k) {
        if (k == sp_x) continue;
        if (sp_a < 0) sp_a = k;
        else sp_b = k;
    }
    int a = tree_.nbr[p][sp_a];
    int b = tree_.nbr[p][sp_b];
    double t_xp = tree_.blen[p][sp_x];
    double t_pa = tree_.blen[p][sp_a];
    double t_pb = tree_.blen[p][sp_b];
    double t_ab = std::clamp(t_pa + t_pb, kMinBlen, kMaxBlen);

    if (a < tree_.n_taxa && b < tree_.n_taxa) return false;

    int leaf_x = (x < tree_.n_taxa) ? x : -1;
    if (x >= tree_.n_taxa) {
        ensure_clv(x, p);
        std::memcpy(spr_x_.data(), node_clv(x), node_stride_ * sizeof(double));
        std::memcpy(sc_x_.data(), node_scale(x), n_pat_ * sizeof(int32_t));
        const int K = K_, S = S_;
        for (size_t p_idx = 0; p_idx < aln_.partitions.size(); ++p_idx) {
            const auto& part = aln_.partitions[p_idx];
            const auto& mod = model_.models[p_idx];
            const double* pi = mod.pi.data();
            const double inv_var = (mod.pinv > 0.0 && mod.pinv < 0.99) ? (1.0 / (1.0 - mod.pinv)) : 1.0;
            double Px[8 * 400], ex[8], omx[8];
            for (int k = 0; k < K; ++k) {
                if (mod.is_f81) {
                    double rk = mod.cat_rates[k] * mod.rate_mult * inv_var;
                    ex[k] = std::exp(-mod.f81_mu * t_xp * rk);
                    omx[k] = 1.0 - ex[k];
                } else {
                    mod.build_P(t_xp, k, Px + static_cast<size_t>(k) * S * S);
                }
            }
            for (size_t pat = part.pat_start; pat < part.pat_end; ++pat) {
                sc_px_[pat] = sc_x_[pat];
                double* dst = spr_px_.data() + pat * pat_stride_;
                const double* src = spr_x_.data() + pat * pat_stride_;
                for (int k = 0; k < K; ++k) {
                    double tmp[20];
                    if (mod.is_f81) f81_apply(pi, ex[k], omx[k], S, src + k * S, tmp);
                    else matvec_S(Px + static_cast<size_t>(k) * S * S, S, src + k * S, tmp);
                    for (int s = 0; s < S; ++s) dst[k * S + s] = pi[s] * tmp[s];
                }
            }
        }
    }

    ensure_spr_stack_depth(static_cast<size_t>(max_radius + 2));

    std::vector<SPRCandidate> cands;
    cands.reserve(128);

    auto search_side = [&](int start_node, int other_node) {
        if (start_node < tree_.n_taxa) return;
        if (other_node >= tree_.n_taxa) {
            ensure_clv(other_node, p);
            std::memcpy(spr_stack_[0].data(), node_clv(other_node), node_stride_ * sizeof(double));
            std::memcpy(spr_sc_stack_[0].data(), node_scale(other_node), n_pat_ * sizeof(int32_t));
        }
        int inc_leaf0 = (other_node < tree_.n_taxa) ? other_node : -1;

        struct DFSFrame {
            int cur;
            int prev_in_pruned;
            double inc_len;
            int depth;
            int child_idx;
            int sib_for_c[2];
            int nxt_for_c[2];
            double t_sib[2];
            double t_nxt[2];
            bool init;
        };
        std::vector<DFSFrame> st;
        st.reserve(max_radius + 2);
        st.push_back(DFSFrame{start_node, p, t_ab, 0, 0, {0, 0}, {0, 0}, {0.0, 0.0}, {0.0, 0.0}, false});

        while (!st.empty()) {
            DFSFrame& f = st.back();
            if (!f.init) {
                f.init = true;
                int c0 = -1, c1 = -1;
                double t0 = 0.0, t1 = 0.0;
                for (int k = 0; k < 3; ++k) {
                    int nb = tree_.nbr[f.cur][k];
                    if (nb == f.prev_in_pruned) continue;
                    if (c0 < 0) { c0 = nb; t0 = tree_.blen[f.cur][k]; }
                    else { c1 = nb; t1 = tree_.blen[f.cur][k]; }
                }
                f.nxt_for_c[0] = c0; f.sib_for_c[0] = c1; f.t_nxt[0] = t0; f.t_sib[0] = t1;
                f.nxt_for_c[1] = c1; f.sib_for_c[1] = c0; f.t_nxt[1] = t1; f.t_sib[1] = t0;
            }
            if (f.child_idx >= 2) {
                st.pop_back();
                continue;
            }
            int ci = f.child_idx++;
            int nxt = f.nxt_for_c[ci];
            int sib = f.sib_for_c[ci];
            double t_nxt = f.t_nxt[ci];
            double t_sib = f.t_sib[ci];
            int d = f.depth;

            if (sib >= tree_.n_taxa) ensure_clv(sib, f.cur);
            const double* b_sib = (sib >= tree_.n_taxa) ? node_clv(sib) : nullptr;
            const int32_t* sc_sib = (sib >= tree_.n_taxa) ? node_scale(sib) : nullptr;
            int leaf_sib = (sib < tree_.n_taxa) ? sib : -1;

            const double* b_inc = (d == 0 && inc_leaf0 >= 0) ? nullptr : spr_stack_[d].data();
            const int32_t* sc_inc = (d == 0 && inc_leaf0 >= 0) ? nullptr : spr_sc_stack_[d].data();
            int leaf_inc = (d == 0) ? inc_leaf0 : -1;

            combine_buffers(b_inc, sc_inc, leaf_inc, f.inc_len,
                            b_sib, sc_sib, leaf_sib, t_sib,
                            spr_stack_[d + 1].data(), spr_sc_stack_[d + 1].data());

            if (nxt >= tree_.n_taxa) ensure_clv(nxt, f.cur);
            const double* b_nxt = (nxt >= tree_.n_taxa) ? node_clv(nxt) : nullptr;
            const int32_t* sc_nxt = (nxt >= tree_.n_taxa) ? node_scale(nxt) : nullptr;
            int leaf_nxt = (nxt < tree_.n_taxa) ? nxt : -1;

            double half = std::max(kMinBlen, 0.5 * t_nxt);
            double est_lnL = fused_spr_score(spr_stack_[d + 1].data(), spr_sc_stack_[d + 1].data(), half,
                                             b_nxt, sc_nxt, leaf_nxt, half,
                                             (leaf_x >= 0) ? nullptr : spr_px_.data(),
                                             (leaf_x >= 0) ? nullptr : sc_px_.data(),
                                             leaf_x, std::max(0.005, t_xp));
            cands.push_back(SPRCandidate{f.cur, nxt, t_nxt, t_xp, est_lnL});

            if (nxt >= tree_.n_taxa && d + 1 < max_radius) {
                st.push_back(DFSFrame{nxt, f.cur, t_nxt, d + 1, 0, {0, 0}, {0, 0}, {0.0, 0.0}, {0.0, 0.0}, false});
            }
        }
    };

    search_side(a, b);
    search_side(b, a);

    if (cands.empty()) return false;

    std::sort(cands.begin(), cands.end(), [](const SPRCandidate& u, const SPRCandidate& v) {
        if (u.est_lnL != v.est_lnL) return u.est_lnL > v.est_lnL;
        if (u.y != v.y) return u.y < v.y;
        return u.z < v.z;
    });

    if (cands[0].est_lnL < cur_lnL - 25.0) return false;

    int n_try = std::min(static_cast<int>(cands.size()), stage2_top_k + 2);

    int sa_p = tree_.slot[p][sp_a];
    int sb_p = tree_.slot[p][sp_b];
    int sx_p = tree_.slot[p][sp_x];

    tree_.connect(a, sa_p, b, sb_p, t_ab);
    invalidate_edge(a, b);
    for (size_t pi = 0; pi < n_parts_; ++pi) {
        clv_dir_[pi * n_int_ + static_cast<size_t>(p - tree_.n_taxa)] = -1;
    }

    double best_lnL = cur_lnL;
    int best_y = -1, best_z = -1;
    double best_t_py = 0.0, best_t_pz = 0.0, best_t_px = 0.0;

    for (int ci = 0; ci < n_try; ++ci) {
        const auto& cand = cands[ci];
        if (cand.est_lnL < cur_lnL - 25.0 && ci > 0) break;
        int y = cand.y, z = cand.z;
        int sy_z = tree_.find_slot(y, z);
        int sz_y = tree_.find_slot(z, y);
        if (sy_z < 0 || sz_y < 0) continue;
        double t_yz = tree_.blen[y][sy_z];
        double half = std::max(kMinBlen, 0.5 * t_yz);

        tree_.connect(p, sp_a, y, sy_z, half);
        tree_.connect(p, sp_b, z, sz_y, half);
        tree_.connect(p, sp_x, x, sx_p, std::clamp(cand.t_xp, kMinBlen, kMaxBlen));
        invalidate_around(p);

        double tp = 0.0, lnL_try = 0.0;
        for (int r = 0; r < 2; ++r) {
            lnL_try = optimize_edge(p, x, tp, 1e-3, 6);
            lnL_try = optimize_edge(p, y, tp, 1e-3, 6);
            lnL_try = optimize_edge(p, z, tp, 1e-3, 6);
        }
        if (lnL_try > best_lnL + min_gain) {
            best_lnL = lnL_try;
            best_y = y;
            best_z = z;
            best_t_px = tree_.get_blen(p, x);
            best_t_py = tree_.get_blen(p, y);
            best_t_pz = tree_.get_blen(p, z);
        }

        tree_.connect(y, sy_z, z, sz_y, t_yz);
        invalidate_edge(y, z);
        for (size_t pi = 0; pi < n_parts_; ++pi) {
            clv_dir_[pi * n_int_ + static_cast<size_t>(p - tree_.n_taxa)] = -1;
        }
    }

    if (best_y >= 0) {
        int sy_z = tree_.find_slot(best_y, best_z);
        int sz_y = tree_.find_slot(best_z, best_y);
        tree_.connect(p, sp_a, best_y, sy_z, best_t_py);
        tree_.connect(p, sp_b, best_z, sz_y, best_t_pz);
        tree_.connect(p, sp_x, x, sx_p, best_t_px);
        invalidate_around(p);
        cur_lnL = best_lnL;
        return true;
    }

    int sa_b = tree_.find_slot(a, b);
    int sb_a = tree_.find_slot(b, a);
    tree_.connect(p, sp_a, a, sa_b, t_pa);
    tree_.connect(p, sp_b, b, sb_a, t_pb);
    tree_.connect(p, sp_x, x, sx_p, t_xp);
    invalidate_around(p);
    return false;
}

void LikelihoodEngine::accumulate_em_counts(size_t part_idx, std::vector<double>& E_N, std::vector<double>& E_T) {
    const int S = S_;
    const int K = K_;
    const auto& part = aln_.partitions[part_idx];
    const auto& mod = model_.models[part_idx];
    const size_t pat_lo = part.pat_start;
    const size_t pat_hi = part.pat_end;
    E_N.assign(static_cast<size_t>(S) * S, 0.0);
    E_T.assign(S, 0.0);
    if (pat_lo >= pat_hi || mod.is_f81) return;

    std::vector<std::pair<int, int>> edges;
    edges.reserve(2 * tree_.n_taxa - 3);
    struct Frame { int u; int parent; };
    std::vector<Frame> st;
    st.push_back({tree_.n_taxa, -1});
    while (!st.empty()) {
        auto [u, p] = st.back();
        st.pop_back();
        if (u < tree_.n_taxa) continue;
        for (int k = 0; k < 3; ++k) {
            int v = tree_.nbr[u][k];
            if (v == p) continue;
            edges.emplace_back(u, v);
            st.push_back({v, u});
        }
    }

    const double inv_var = (mod.pinv > 0.0 && mod.pinv < 0.99) ? (1.0 / (1.0 - mod.pinv)) : 1.0;
    const double* evals = mod.evals.data();
    const double* PL = mod.p_left.data();
    const double* PR = mod.p_right.data();
    const double* cw = mod.cat_weights.data();
    const double* pi = mod.pi.data();
    const uint32_t* weights = aln_.weights.data();

    std::vector<double> Q(static_cast<size_t>(S) * S, 0.0);
    {
        int idx = 0;
        double inv_norm = 1.0 / std::max(1e-12, mod.norm_rate);
        for (int i = 0; i < S; ++i) {
            for (int j = i + 1; j < S; ++j) {
                double r = std::max(1e-6, mod.R[idx++]) * inv_norm;
                Q[static_cast<size_t>(i) * S + j] = r * pi[j];
                Q[static_cast<size_t>(j) * S + i] = r * pi[i];
            }
        }
    }

    const size_t n_codes = (S == 4) ? 16 : 24;
    std::vector<double> pr_leaf(n_codes * S, 0.0);
    for (size_t code = 0; code < n_codes; ++code) {
        double lv[20];
        aln_.fill_leaf_lik(static_cast<uint8_t>(code), lv);
        for (int m = 0; m < S; ++m) {
            double s = 0.0;
            for (int a = 0; a < S; ++a) s += PR[static_cast<size_t>(m) * S + a] * lv[a];
            pr_leaf[code * S + m] = s;
        }
    }

    std::vector<double> M_acc(static_cast<size_t>(K) * S * S, 0.0);
    std::vector<double> J_mat(static_cast<size_t>(K) * S * S, 0.0);
    std::vector<double> exp_lt(static_cast<size_t>(K) * S, 0.0);
    std::vector<double> tmp_mat(static_cast<size_t>(S) * S, 0.0);
    std::vector<double> F_mat(static_cast<size_t>(S) * S, 0.0);
    double tu[8][20], tv[8][20];

    for (const auto& [u, v] : edges) {
        double t_branch = tree_.get_blen(u, v);
        if (t_branch <= 1e-10) continue;
        if (u >= tree_.n_taxa) ensure_clv_range(u, v, part_idx, part_idx + 1);
        if (v >= tree_.n_taxa) ensure_clv_range(v, u, part_idx, part_idx + 1);
        const double* bu = (u >= tree_.n_taxa) ? node_clv(u) : nullptr;
        const double* bv = (v >= tree_.n_taxa) ? node_clv(v) : nullptr;
        const uint8_t* du = (u < tree_.n_taxa) ? (aln_.data.data() + static_cast<size_t>(u) * n_pat_) : nullptr;
        const uint8_t* dv = (v < tree_.n_taxa) ? (aln_.data.data() + static_cast<size_t>(v) * n_pat_) : nullptr;
        const int32_t* scu = (u >= tree_.n_taxa) ? node_scale(u) : nullptr;
        const int32_t* scv = (v >= tree_.n_taxa) ? node_scale(v) : nullptr;

        std::fill(M_acc.begin(), M_acc.end(), 0.0);
        for (int k = 0; k < K; ++k) {
            double t = t_branch * mod.cat_rates[k] * mod.rate_mult * inv_var;
            double* ek = exp_lt.data() + static_cast<size_t>(k) * S;
            for (int m = 0; m < S; ++m) ek[m] = std::exp(evals[m] * t);
            double* jk = J_mat.data() + static_cast<size_t>(k) * S * S;
            for (int m = 0; m < S; ++m) {
                for (int n = 0; n < S; ++n) {
                    double diff = evals[m] - evals[n];
                    jk[static_cast<size_t>(m) * S + n] = (std::fabs(diff) < 1e-9) ? (t * ek[m]) : ((ek[m] - ek[n]) / diff);
                }
            }
        }

        for (size_t pat = pat_lo; pat < pat_hi; ++pat) {
            double L_tot = 0.0;
            const double* pu_leaf = du ? (pr_leaf.data() + static_cast<size_t>(du[pat]) * S) : nullptr;
            const double* pv_leaf = dv ? (pr_leaf.data() + static_cast<size_t>(dv[pat]) * S) : nullptr;

            for (int k = 0; k < K; ++k) {
                const double* pu;
                const double* pv;
                if (pu_leaf) {
                    pu = pu_leaf;
                } else {
                    const double* lu = bu + pat * pat_stride_ + k * S;
                    for (int m = 0; m < S; ++m) {
                        double s = 0.0;
                        const double* pr = PR + static_cast<size_t>(m) * S;
                        for (int a = 0; a < S; ++a) s += pr[a] * lu[a];
                        tu[k][m] = s;
                    }
                    pu = tu[k];
                }
                if (pv_leaf) {
                    pv = pv_leaf;
                } else {
                    const double* lv = bv + pat * pat_stride_ + k * S;
                    for (int m = 0; m < S; ++m) {
                        double s = 0.0;
                        const double* pr = PR + static_cast<size_t>(m) * S;
                        for (int a = 0; a < S; ++a) s += pr[a] * lv[a];
                        tv[k][m] = s;
                    }
                    pv = tv[k];
                }
                const double* ek = exp_lt.data() + static_cast<size_t>(k) * S;
                double lk = 0.0;
                for (int m = 0; m < S; ++m) lk += ek[m] * pu[m] * pv[m];
                L_tot += cw[k] * lk;
            }
            if (mod.pinv > 0.0) {
                L_tot *= (1.0 - mod.pinv);
                int8_t cs = const_state_[pat];
                if (cs >= 0) {
                    int32_t sc = (scu ? scu[pat] : 0) + (scv ? scv[pat] : 0);
                    if (sc == 0) L_tot += mod.pinv * pi[cs];
                }
            }
            if (L_tot <= 1e-300) continue;
            const double inv_L = static_cast<double>(weights[pat]) * (1.0 - mod.pinv) / L_tot;
            for (int k = 0; k < K; ++k) {
                const double* pu = pu_leaf ? pu_leaf : tu[k];
                const double* pv = pv_leaf ? pv_leaf : tv[k];
                double coef = inv_L * cw[k];
                double* mk = M_acc.data() + static_cast<size_t>(k) * S * S;
                for (int m = 0; m < S; ++m) {
                    double cm = coef * pu[m];
                    double* mrow = mk + static_cast<size_t>(m) * S;
                    for (int n = 0; n < S; ++n) mrow[n] += cm * pv[n];
                }
            }
        }

        for (int k = 0; k < K; ++k) {
            double* mk = M_acc.data() + static_cast<size_t>(k) * S * S;
            const double* jk = J_mat.data() + static_cast<size_t>(k) * S * S;
            for (size_t idx = 0; idx < static_cast<size_t>(S) * S; ++idx) mk[idx] *= jk[idx];

            for (int m = 0; m < S; ++m) {
                const double* mrow = mk + static_cast<size_t>(m) * S;
                for (int j = 0; j < S; ++j) {
                    double s = 0.0;
                    const double* plj = PL + static_cast<size_t>(j) * S;
                    for (int n = 0; n < S; ++n) s += mrow[n] * plj[n];
                    tmp_mat[static_cast<size_t>(m) * S + j] = s;
                }
            }
            for (int i = 0; i < S; ++i) {
                for (int j = 0; j < S; ++j) {
                    double s = 0.0;
                    for (int m = 0; m < S; ++m) {
                        s += PR[static_cast<size_t>(m) * S + i] * tmp_mat[static_cast<size_t>(m) * S + j];
                    }
                    F_mat[static_cast<size_t>(i) * S + j] = s;
                }
            }
            for (int i = 0; i < S; ++i) {
                double ti = F_mat[static_cast<size_t>(i) * S + i];
                if (ti > 0.0) E_T[i] += ti;
                for (int j = 0; j < S; ++j) {
                    if (i == j) continue;
                    double nij = Q[static_cast<size_t>(i) * S + j] * F_mat[static_cast<size_t>(i) * S + j];
                    if (nij > 0.0) E_N[static_cast<size_t>(i) * S + j] += nij;
                }
            }
        }
    }
}

}  // namespace arborml
