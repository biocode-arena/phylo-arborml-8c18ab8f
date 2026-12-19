#include "distance.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <omp.h>

namespace arborml {

namespace {

constexpr double kMaxDist = 5.0;
constexpr double kLogFloor = 1e-4;

double safe_neg_log(double x) {
    if (x <= kLogFloor) return -std::log(kLogFloor);
    if (x >= 1.0) return 0.0;
    return -std::log(x);
}

double dna_pair_dist(const uint8_t* a, const uint8_t* b, const uint32_t* w, size_t n_pat,
                     const double* pi, double f81_b, DistModel model) {
    double total = 0.0;
    double diff = 0.0;
    double ts_ag = 0.0;
    double ts_ct = 0.0;
    double counts_mat[4][4] = {};
    double ca[4] = {}, cb[4] = {};

    for (size_t p = 0; p < n_pat; ++p) {
        uint8_t x = a[p];
        uint8_t y = b[p];
        if (x >= 4 || y >= 4) continue;
        double wp = static_cast<double>(w[p]);
        total += wp;
        if (x != y) {
            diff += wp;
            if ((x == 0 && y == 2) || (x == 2 && y == 0)) ts_ag += wp;
            else if ((x == 1 && y == 3) || (x == 3 && y == 1)) ts_ct += wp;
        }
        if (model == DistModel::LogDet) {
            counts_mat[x][y] += wp;
            ca[x] += wp;
            cb[y] += wp;
        }
    }

    if (total <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    double pd = diff / total;
    if (pd <= 0.0) return 0.0;

    if (model == DistModel::JC69) {
        double arg = 1.0 - (4.0 / 3.0) * pd;
        if (arg <= kLogFloor) return std::numeric_limits<double>::quiet_NaN();
        return std::min(kMaxDist, -0.75 * std::log(arg));
    }
    if (model == DistModel::F81) {
        double arg = 1.0 - pd / f81_b;
        if (arg <= kLogFloor) return std::numeric_limits<double>::quiet_NaN();
        return std::min(kMaxDist, -f81_b * std::log(arg));
    }
    if (model == DistModel::K2P) {
        double P = (ts_ag + ts_ct) / total;
        double Q = (diff - ts_ag - ts_ct) / total;
        double a1 = 1.0 - 2.0 * P - Q;
        double a2 = 1.0 - 2.0 * Q;
        if (a1 <= kLogFloor || a2 <= kLogFloor) return std::numeric_limits<double>::quiet_NaN();
        return std::min(kMaxDist, -0.5 * std::log(a1) - 0.25 * std::log(a2));
    }
    if (model == DistModel::LogDet) {
        // Regularized 4x4 determinant for LogDet distance
        double f[4][4];
        double eps = 0.01 / std::max(1.0, total);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                f[i][j] = (counts_mat[i][j] + eps) / (total + 16.0 * eps);
        // 4x4 determinant via Gaussian elimination
        double m[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                m[i][j] = f[i][j];
        double det = 1.0;
        for (int k = 0; k < 4; ++k) {
            int piv = k;
            for (int i = k + 1; i < 4; ++i)
                if (std::fabs(m[i][k]) > std::fabs(m[piv][k])) piv = i;
            if (piv != k) {
                det = -det;
                for (int j = k; j < 4; ++j) std::swap(m[k][j], m[piv][j]);
            }
            if (std::fabs(m[k][k]) < 1e-18) return std::numeric_limits<double>::quiet_NaN();
            det *= m[k][k];
            for (int i = k + 1; i < 4; ++i) {
                double factor = m[i][k] / m[k][k];
                for (int j = k + 1; j < 4; ++j) m[i][j] -= factor * m[k][j];
            }
        }
        if (det <= 0.0) return std::numeric_limits<double>::quiet_NaN();
        double pa_prod = 1.0, pb_prod = 1.0;
        for (int i = 0; i < 4; ++i) {
            pa_prod *= (ca[i] + 4.0 * eps) / (total + 16.0 * eps);
            pb_prod *= (cb[i] + 4.0 * eps) / (total + 16.0 * eps);
        }
        double val = -0.25 * (std::log(det) - 0.5 * (std::log(pa_prod) + std::log(pb_prod)));
        return std::min(kMaxDist, std::max(0.0, val));
    }

    // TN93 (default for Auto / TN93)
    double pA = pi[0], pC = pi[1], pG = pi[2], pT = pi[3];
    double pR = pA + pG;
    double pY = pC + pT;
    double P1 = ts_ag / total;
    double P2 = ts_ct / total;
    double Q = (diff - ts_ag - ts_ct) / total;
    double a1 = 1.0 - P1 * pR / (2.0 * pA * pG) - Q / (2.0 * pR);
    double a2 = 1.0 - P2 * pY / (2.0 * pC * pT) - Q / (2.0 * pY);
    double b_term = 1.0 - Q / (2.0 * pR * pY);
    if (a1 <= kLogFloor || a2 <= kLogFloor || b_term <= kLogFloor) {
        // Fallback to F81 if TN93 saturates slightly earlier on rare pairs
        double arg = 1.0 - pd / f81_b;
        if (arg <= kLogFloor) return std::numeric_limits<double>::quiet_NaN();
        return std::min(kMaxDist, -f81_b * std::log(arg));
    }
    double c1 = 2.0 * pA * pG / pR;
    double c2 = 2.0 * pC * pT / pY;
    double c3 = 2.0 * (pA * pG * pY / pR + pC * pT * pR / pY - pR * pY);
    double d = -c1 * std::log(a1) - c2 * std::log(a2) + c3 * std::log(b_term);
    // Note: in standard TN93, d = -c1 ln(a1) - c2 ln(a2) - 2*(pR*pY - pA*pG*pY/pR - pC*pT*pR/pY) ln(b)
    if (!std::isfinite(d) || d < 0.0) {
        double arg = 1.0 - pd / f81_b;
        if (arg <= kLogFloor) return std::numeric_limits<double>::quiet_NaN();
        return std::min(kMaxDist, -f81_b * std::log(arg));
    }
    return std::min(kMaxDist, d);
}

double protein_pair_dist(const uint8_t* a, const uint8_t* b, const uint32_t* w, size_t n_pat,
                         double f81_b, bool use_f81) {
    double total = 0.0;
    double diff = 0.0;
    for (size_t p = 0; p < n_pat; ++p) {
        uint8_t x = a[p];
        uint8_t y = b[p];
        if (x >= 20 || y >= 20) continue;
        double wp = static_cast<double>(w[p]);
        total += wp;
        if (x != y) diff += wp;
    }
    if (total <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    double pd = diff / total;
    if (pd <= 0.0) return 0.0;
    double b_coeff = use_f81 ? f81_b : (19.0 / 20.0);
    double arg = 1.0 - pd / b_coeff;
    if (arg <= kLogFloor) return std::numeric_limits<double>::quiet_NaN();
    return std::min(kMaxDist, -b_coeff * std::log(arg));
}

}  // namespace

std::vector<double> compute_distance_matrix(const Alignment& aln, DistModel model, int threads) {
    const size_t n = aln.n_taxa;
    const size_t np = aln.n_patterns;
    std::vector<double> D(n * n, 0.0);
    if (n <= 1) return D;

    if (model == DistModel::Auto) {
        model = (aln.seq_type == SeqType::DNA) ? DistModel::TN93 : DistModel::F81;
    }

    double sum_pi_sq = 0.0;
    for (double f : aln.global_emp_freqs) sum_pi_sq += f * f;
    double f81_b = std::max(1e-4, 1.0 - sum_pi_sq);
    const double* pi = aln.global_emp_freqs.data();
    const uint32_t* w = aln.weights.data();

    const int use_threads = (n >= 32 && threads > 1) ? threads : 1;
    #pragma omp parallel for num_threads(use_threads) schedule(static) if(use_threads > 1)
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* a = aln.data.data() + i * np;
        for (size_t j = i + 1; j < n; ++j) {
            const uint8_t* b = aln.data.data() + j * np;
            double d = 0.0;
            if (aln.seq_type == SeqType::DNA) {
                d = dna_pair_dist(a, b, w, np, pi, f81_b, model);
            } else {
                d = protein_pair_dist(a, b, w, np, f81_b, model == DistModel::F81);
            }
            D[i * n + j] = d;
            D[j * n + i] = d;
        }
    }

    // Deterministically impute saturated / non-overlapping pairs using max finite distance + margin
    // (or fallback constant if all pairs saturated).
    double max_fin = 0.0;
    size_t n_fin = 0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            double v = D[i * n + j];
            if (std::isfinite(v)) {
                if (v > max_fin) max_fin = v;
                ++n_fin;
            }
        }
    }
    double fallback = (n_fin > 0) ? std::min(kMaxDist, std::max(0.5, max_fin * 1.15)) : safe_neg_log(kLogFloor);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            if (!std::isfinite(D[i * n + j])) {
                D[i * n + j] = fallback;
                D[j * n + i] = fallback;
            }
        }
    }
    return D;
}

}  // namespace arborml
