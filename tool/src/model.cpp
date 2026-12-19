#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace arborml {

namespace {

// Regularized lower incomplete gamma P(a, x) = (1/Gamma(a)) int_0^x t^{a-1} e^{-t} dt
double gammainc_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    if (a <= 0.0) return 1.0;
    const double gln = std::lgamma(a);
    if (x < a + 1.0) {
        // Series representation
        double ap = a;
        double del = 1.0 / a;
        double sum = del;
        for (int n = 1; n <= 200; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
        }
        double val = sum * std::exp(-x + a * std::log(x) - gln);
        return std::clamp(val, 0.0, 1.0);
    } else {
        // Lentz continued fraction for Q(a, x) = 1 - P(a, x)
        constexpr double FPMIN = 1e-300;
        double b = x + 1.0 - a;
        double c = 1.0 / FPMIN;
        double d = 1.0 / std::max(std::fabs(b), FPMIN);
        if (b < 0.0) d = -d;
        double h = d;
        for (int i = 1; i <= 200; ++i) {
            double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
            b += 2.0;
            d = an * d + b;
            if (std::fabs(d) < FPMIN) d = FPMIN;
            c = b + an / c;
            if (std::fabs(c) < FPMIN) c = FPMIN;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (std::fabs(del - 1.0) < 1e-14) break;
        }
        double q = std::exp(-x + a * std::log(x) - gln) * h;
        return std::clamp(1.0 - q, 0.0, 1.0);
    }
}

// Invert P(a, x) = p for x >= 0 via bracketed Newton-Raphson / bisection.
double inv_gammainc_p(double a, double p) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1e6;
    // Initial bracket
    double lo = 0.0;
    double hi = std::max(1.0, a * 2.0);
    while (gammainc_p(a, hi) < p && hi < 1e8) hi *= 2.0;

    // Initial guess (Wilson-Hilferty approximation when a > 0.15)
    double x = 0.5 * (lo + hi);
    if (a > 0.15) {
        // Approximate inverse standard normal via rational approximation (Acklam-free simple logistic/erfc?
        // Actually bisection + Newton converges in ~10 steps anyway from midpoint or a).
        x = std::clamp(a, lo, hi);
    }
    const double gln = std::lgamma(a);
    for (int iter = 0; iter < 80; ++iter) {
        double fx = gammainc_p(a, x) - p;
        if (std::fabs(fx) < 1e-13) break;
        if (fx < 0.0) lo = x;
        else hi = x;
        if (hi - lo <= 1e-13 * std::max(1.0, x)) break;
        // PDF of Gamma(a, 1)
        double pdf = (x > 0.0) ? std::exp(-x + (a - 1.0) * std::log(x) - gln) : 0.0;
        double x_new = (pdf > 1e-30) ? (x - fx / pdf) : 0.5 * (lo + hi);
        if (!(x_new > lo && x_new < hi)) x_new = 0.5 * (lo + hi);
        x = x_new;
    }
    return x;
}

}  // namespace

void compute_gamma_rates(double alpha, int K, std::vector<double>& rates_out) {
    rates_out.assign(K, 1.0);
    if (K <= 1) return;
    alpha = std::clamp(alpha, 0.02, 100.0);
    double prev_cdf = 0.0;
    double sum = 0.0;
    for (int k = 0; k < K; ++k) {
        double next_cdf;
        if (k == K - 1) {
            next_cdf = 1.0;
        } else {
            double q = inv_gammainc_p(alpha, static_cast<double>(k + 1) / static_cast<double>(K));
            next_cdf = gammainc_p(alpha + 1.0, q);
        }
        double r = static_cast<double>(K) * std::max(0.0, next_cdf - prev_cdf);
        r = std::max(1e-6, r);
        rates_out[k] = r;
        sum += r;
        prev_cdf = next_cdf;
    }
    double mean = sum / static_cast<double>(K);
    if (mean > 0.0) {
        for (double& r : rates_out) r /= mean;
    }
}

void jacobi_eigen_symmetric(int n, const double* A_in, double* evals_out, double* evecs_out) {
    std::vector<double> A(A_in, A_in + static_cast<size_t>(n) * n);
    std::vector<double> V(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) V[static_cast<size_t>(i) * n + i] = 1.0;

    // Symmetrize strictly
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double avg = 0.5 * (A[static_cast<size_t>(i) * n + j] + A[static_cast<size_t>(j) * n + i]);
            A[static_cast<size_t>(i) * n + j] = avg;
            A[static_cast<size_t>(j) * n + i] = avg;
        }
    }

    const int max_sweeps = (n <= 4) ? 40 : 80;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[static_cast<size_t>(p) * n + q];
                off += apq * apq;
            }
        }
        if (std::sqrt(off) < 1e-14) break;

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[static_cast<size_t>(p) * n + q];
                double app = A[static_cast<size_t>(p) * n + p];
                double aqq = A[static_cast<size_t>(q) * n + q];
                if (std::fabs(apq) <= 1e-15 * (std::fabs(app) + std::fabs(aqq) + 1e-30)) continue;

                double tau = (aqq - app) / (2.0 * apq);
                double t;
                if (tau >= 0.0) {
                    t = 1.0 / (tau + std::hypot(1.0, tau));
                } else {
                    t = -1.0 / (-tau + std::hypot(1.0, tau));
                }
                double c = 1.0 / std::hypot(1.0, t);
                double s = t * c;

                A[static_cast<size_t>(p) * n + p] = app - t * apq;
                A[static_cast<size_t>(q) * n + q] = aqq + t * apq;
                A[static_cast<size_t>(p) * n + q] = 0.0;
                A[static_cast<size_t>(q) * n + p] = 0.0;

                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    double akp = A[static_cast<size_t>(k) * n + p];
                    double akq = A[static_cast<size_t>(k) * n + q];
                    double nkp = c * akp - s * akq;
                    double nkq = s * akp + c * akq;
                    A[static_cast<size_t>(k) * n + p] = nkp;
                    A[static_cast<size_t>(p) * n + k] = nkp;
                    A[static_cast<size_t>(k) * n + q] = nkq;
                    A[static_cast<size_t>(q) * n + k] = nkq;
                }
                for (int k = 0; k < n; ++k) {
                    double vkp = V[static_cast<size_t>(k) * n + p];
                    double vkq = V[static_cast<size_t>(k) * n + q];
                    V[static_cast<size_t>(k) * n + p] = c * vkp - s * vkq;
                    V[static_cast<size_t>(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    // Sort eigenvalues descending deterministically.
    std::vector<int> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int i, int j) {
        double ei = A[static_cast<size_t>(i) * n + i];
        double ej = A[static_cast<size_t>(j) * n + j];
        if (ei != ej) return ei > ej;
        return i < j;
    });

    for (int col = 0; col < n; ++col) {
        int src = ord[col];
        evals_out[col] = A[static_cast<size_t>(src) * n + src];
        // Deterministic sign convention: make largest-magnitude component positive.
        int max_row = 0;
        double max_abs = -1.0;
        for (int r = 0; r < n; ++r) {
            double val = std::fabs(V[static_cast<size_t>(r) * n + src]);
            if (val > max_abs) {
                max_abs = val;
                max_row = r;
            }
        }
        double sign = (V[static_cast<size_t>(max_row) * n + src] < 0.0) ? -1.0 : 1.0;
        for (int r = 0; r < n; ++r) {
            evecs_out[static_cast<size_t>(r) * n + col] = sign * V[static_cast<size_t>(r) * n + src];
        }
    }
}

void SubModel::init_f81(int n_states, const std::vector<double>& freqs, RateHetMode rmode, int cats) {
    S = n_states;
    is_f81 = true;
    pi = freqs;
    double sum = 0.0;
    for (double& p : pi) {
        p = std::max(1e-4, p);
        sum += p;
    }
    for (double& p : pi) p /= sum;
    R.assign(S * (S - 1) / 2, 1.0);
    rate_mode = rmode;
    n_cats = (rmode == RateHetMode::None) ? 1 : cats;
    alpha = 1.0;
    pinv = 0.0;
    rate_mult = 1.0;
    cat_weights.assign(n_cats, 1.0 / static_cast<double>(n_cats));
    update_gamma_rates();
    update_eigen();
}

void SubModel::init_gtr(int n_states, const std::vector<double>& freqs, const std::vector<double>& exch,
                        RateHetMode rmode, int cats) {
    S = n_states;
    is_f81 = false;
    pi = freqs;
    double sum = 0.0;
    for (double& p : pi) {
        p = std::max(1e-4, p);
        sum += p;
    }
    for (double& p : pi) p /= sum;
    R = exch;
    for (double& r : R) r = std::clamp(r, 1e-4, 100.0);
    rate_mode = rmode;
    n_cats = (rmode == RateHetMode::None) ? 1 : cats;
    alpha = 1.0;
    pinv = 0.0;
    rate_mult = 1.0;
    cat_weights.assign(n_cats, 1.0 / static_cast<double>(n_cats));
    update_gamma_rates();
    update_eigen();
}

void SubModel::update_gamma_rates() {
    if (rate_mode == RateHetMode::None || n_cats <= 1) {
        cat_rates.assign(1, 1.0);
        cat_weights.assign(1, 1.0);
        return;
    }
    if (rate_mode == RateHetMode::Gamma4) {
        cat_weights.assign(n_cats, 1.0 / static_cast<double>(n_cats));
        compute_gamma_rates(alpha, n_cats, cat_rates);
    } else {
        if (static_cast<int>(cat_rates.size()) != n_cats || static_cast<int>(cat_weights.size()) != n_cats) {
            cat_weights.assign(n_cats, 1.0 / static_cast<double>(n_cats));
            compute_gamma_rates(alpha, n_cats, cat_rates);
        }
        normalize_freerates();
    }
}

void SubModel::normalize_freerates() {
    double wsum = 0.0;
    for (double& w : cat_weights) {
        w = std::max(1e-4, w);
        wsum += w;
    }
    for (double& w : cat_weights) w /= wsum;
    double mean = 0.0;
    for (int k = 0; k < n_cats; ++k) {
        cat_rates[k] = std::clamp(cat_rates[k], 1e-5, 50.0);
        mean += cat_weights[k] * cat_rates[k];
    }
    if (mean > 0.0) {
        for (int k = 0; k < n_cats; ++k) cat_rates[k] /= mean;
    }
}

void SubModel::update_eigen() {
    double sum_pi_sq = 0.0;
    for (double p : pi) sum_pi_sq += p * p;
    f81_mu = 1.0 / std::max(1e-6, 1.0 - sum_pi_sq);

    if (is_f81) {
        norm_rate = 1.0 / f81_mu;
        evals.assign(S, -f81_mu);
        evals[0] = 0.0;
        return;
    }

    // Build symmetric matrix A = D_pi^{1/2} Q D_pi^{-1/2}
    std::vector<double> sqrt_pi(S);
    for (int i = 0; i < S; ++i) sqrt_pi[i] = std::sqrt(pi[i]);

    std::vector<double> A(static_cast<size_t>(S) * S, 0.0);
    std::vector<double> diag(S, 0.0);
    int idx = 0;
    for (int i = 0; i < S; ++i) {
        for (int j = i + 1; j < S; ++j) {
            double r = std::max(1e-6, R[idx++]);
            double qij = r * pi[j];
            double qji = r * pi[i];
            diag[i] -= qij;
            diag[j] -= qji;
            double aij = r * sqrt_pi[i] * sqrt_pi[j];
            A[static_cast<size_t>(i) * S + j] = aij;
            A[static_cast<size_t>(j) * S + i] = aij;
        }
    }
    double avg_rate = 0.0;
    for (int i = 0; i < S; ++i) {
        A[static_cast<size_t>(i) * S + i] = diag[i];
        avg_rate -= pi[i] * diag[i];
    }
    norm_rate = std::max(1e-12, avg_rate);
    const double inv_rate = 1.0 / norm_rate;
    for (double& x : A) x *= inv_rate;

    evals.assign(S, 0.0);
    std::vector<double> V(static_cast<size_t>(S) * S, 0.0);
    jacobi_eigen_symmetric(S, A.data(), evals.data(), V.data());

    // Clamp tiny positive numerical noise on the zero eigenvalue to 0.0; ensure non-positive.
    evals[0] = 0.0;
    for (int m = 1; m < S; ++m) {
        if (evals[m] > 0.0) evals[m] = 0.0;
    }

    p_left.assign(static_cast<size_t>(S) * S, 0.0);
    p_right.assign(static_cast<size_t>(S) * S, 0.0);
    for (int i = 0; i < S; ++i) {
        double inv_sp = 1.0 / sqrt_pi[i];
        double sp = sqrt_pi[i];
        for (int m = 0; m < S; ++m) {
            double vim = V[static_cast<size_t>(i) * S + m];
            p_left[static_cast<size_t>(i) * S + m] = vim * inv_sp;
            p_right[static_cast<size_t>(m) * S + i] = vim * sp;
        }
    }
}

void SubModel::build_P(double t_branch, int k, double* out_P, double* out_dP, double* out_d2P) const {
    const double r = cat_rates[k] * rate_mult;
    // Account for (1 - pinv) scaling of variable site branch rates? Standard +I+G model keeps
    // branch length = expected subs per site overall, so variable-site rate divides by (1 - pinv).
    const double inv_var = (pinv > 0.0 && pinv < 0.99) ? (1.0 / (1.0 - pinv)) : 1.0;
    const double rk = r * inv_var;
    const double t = t_branch * rk;

    if (is_f81) {
        const double e = std::exp(-f81_mu * t);
        const double om_e = 1.0 - e;
        const double c1 = -f81_mu * rk * e;
        const double c2 = f81_mu * f81_mu * rk * rk * e;
        for (int i = 0; i < S; ++i) {
            double* prow = out_P + static_cast<size_t>(i) * S;
            for (int j = 0; j < S; ++j) {
                prow[j] = om_e * pi[j];
            }
            prow[i] += e;
        }
        if (out_dP) {
            for (int i = 0; i < S; ++i) {
                double* drow = out_dP + static_cast<size_t>(i) * S;
                for (int j = 0; j < S; ++j) drow[j] = -c1 * pi[j];
                drow[i] += c1;
            }
        }
        if (out_d2P) {
            for (int i = 0; i < S; ++i) {
                double* d2row = out_d2P + static_cast<size_t>(i) * S;
                for (int j = 0; j < S; ++j) d2row[j] = -c2 * pi[j];
                d2row[i] += c2;
            }
        }
        return;
    }

    double ex[20] = {}, dex[20] = {}, d2ex[20] = {};
    for (int m = 0; m < S; ++m) {
        double lm = evals[m];
        double em = std::exp(lm * t);
        ex[m] = em;
        if (out_dP) {
            double lmr = lm * rk;
            dex[m] = lmr * em;
            if (out_d2P) d2ex[m] = lmr * lmr * em;
        }
    }

    if (S == 4) {
        for (int i = 0; i < 4; ++i) {
            const double* pl = p_left.data() + i * 4;
            for (int j = 0; j < 4; ++j) {
                double p = pl[0] * ex[0] * p_right[0 * 4 + j] +
                           pl[1] * ex[1] * p_right[1 * 4 + j] +
                           pl[2] * ex[2] * p_right[2 * 4 + j] +
                           pl[3] * ex[3] * p_right[3 * 4 + j];
                out_P[i * 4 + j] = (p < 0.0) ? 0.0 : p;
                if (out_dP) {
                    out_dP[i * 4 + j] = pl[0] * dex[0] * p_right[0 * 4 + j] +
                                        pl[1] * dex[1] * p_right[1 * 4 + j] +
                                        pl[2] * dex[2] * p_right[2 * 4 + j] +
                                        pl[3] * dex[3] * p_right[3 * 4 + j];
                }
                if (out_d2P) {
                    out_d2P[i * 4 + j] = pl[0] * d2ex[0] * p_right[0 * 4 + j] +
                                         pl[1] * d2ex[1] * p_right[1 * 4 + j] +
                                         pl[2] * d2ex[2] * p_right[2 * 4 + j] +
                                         pl[3] * d2ex[3] * p_right[3 * 4 + j];
                }
            }
        }
    } else {
        for (int i = 0; i < S; ++i) {
            const double* pl = p_left.data() + static_cast<size_t>(i) * S;
            double* prow = out_P + static_cast<size_t>(i) * S;
            double* drow = out_dP ? (out_dP + static_cast<size_t>(i) * S) : nullptr;
            double* d2row = out_d2P ? (out_d2P + static_cast<size_t>(i) * S) : nullptr;
            for (int j = 0; j < S; ++j) {
                double p = 0.0, d = 0.0, d2 = 0.0;
                for (int m = 0; m < S; ++m) {
                    double w = pl[m] * p_right[static_cast<size_t>(m) * S + j];
                    p += w * ex[m];
                    if (drow) d += w * dex[m];
                    if (d2row) d2 += w * d2ex[m];
                }
                prow[j] = (p < 0.0) ? 0.0 : p;
                if (drow) drow[j] = d;
                if (d2row) d2row[j] = d2;
            }
        }
    }
}

void SubModel::build_leaf_P(double t_branch, int k, double* out_leaf_P,
                            double* out_leaf_dP, double* out_leaf_d2P) const {
    double P[400], dP[400], d2P[400];
    build_P(t_branch, k, P, out_leaf_dP ? dP : nullptr, out_leaf_d2P ? d2P : nullptr);

    if (S == 4) {
        // 16 DNA codes
        for (int code = 0; code < 16; ++code) {
            uint8_t mask = Alignment::dna_mask(static_cast<uint8_t>(code));
            double* dst = out_leaf_P + code * 4;
            double* ddst = out_leaf_dP ? (out_leaf_dP + code * 4) : nullptr;
            double* d2dst = out_leaf_d2P ? (out_leaf_d2P + code * 4) : nullptr;
            if (mask == 0xF) {
                for (int i = 0; i < 4; ++i) {
                    dst[i] = 1.0;
                    if (ddst) ddst[i] = 0.0;
                    if (d2dst) d2dst[i] = 0.0;
                }
            } else {
                for (int i = 0; i < 4; ++i) {
                    double s = 0.0, sd = 0.0, sd2 = 0.0;
                    for (int j = 0; j < 4; ++j) {
                        if (mask & (1u << j)) {
                            s += P[i * 4 + j];
                            if (ddst) sd += dP[i * 4 + j];
                            if (d2dst) sd2 += d2P[i * 4 + j];
                        }
                    }
                    dst[i] = s;
                    if (ddst) ddst[i] = sd;
                    if (d2dst) d2dst[i] = sd2;
                }
            }
        }
    } else {
        // 24 Protein codes: 0..19 exact, 20=B(2,3), 21=Z(5,6), 22=J(9,10), 23=unknown
        for (int code = 0; code < 20; ++code) {
            double* dst = out_leaf_P + code * 20;
            double* ddst = out_leaf_dP ? (out_leaf_dP + code * 20) : nullptr;
            double* d2dst = out_leaf_d2P ? (out_leaf_d2P + code * 20) : nullptr;
            for (int i = 0; i < 20; ++i) {
                dst[i] = P[i * 20 + code];
                if (ddst) ddst[i] = dP[i * 20 + code];
                if (d2dst) d2dst[i] = d2P[i * 20 + code];
            }
        }
        auto fill_pair = [&](int code, int a, int b) {
            double* dst = out_leaf_P + code * 20;
            double* ddst = out_leaf_dP ? (out_leaf_dP + code * 20) : nullptr;
            double* d2dst = out_leaf_d2P ? (out_leaf_d2P + code * 20) : nullptr;
            for (int i = 0; i < 20; ++i) {
                dst[i] = P[i * 20 + a] + P[i * 20 + b];
                if (ddst) ddst[i] = dP[i * 20 + a] + dP[i * 20 + b];
                if (d2dst) d2dst[i] = d2P[i * 20 + a] + d2P[i * 20 + b];
            }
        };
        fill_pair(20, 2, 3);
        fill_pair(21, 5, 6);
        fill_pair(22, 9, 10);
        double* dst = out_leaf_P + 23 * 20;
        double* ddst = out_leaf_dP ? (out_leaf_dP + 23 * 20) : nullptr;
        double* d2dst = out_leaf_d2P ? (out_leaf_d2P + 23 * 20) : nullptr;
        for (int i = 0; i < 20; ++i) {
            dst[i] = 1.0;
            if (ddst) ddst[i] = 0.0;
            if (d2dst) d2dst[i] = 0.0;
        }
    }
}

void PartitionModel::init_default(const Alignment& aln, RateHetMode rmode, int cats, bool force_f81) {
    seq_type = aln.seq_type;
    n_states = aln.n_states;
    models.resize(aln.partitions.size());
    for (size_t p = 0; p < aln.partitions.size(); ++p) {
        // For tiny partitions (< 80 sites), regularize empirical frequencies slightly toward global
        std::vector<double> freqs = aln.partitions[p].emp_freqs;
        if (aln.partitions.size() > 1 && aln.partitions[p].raw_site_count < 80) {
            double w = static_cast<double>(aln.partitions[p].raw_site_count) / 80.0;
            for (int s = 0; s < n_states; ++s) {
                freqs[s] = w * freqs[s] + (1.0 - w) * aln.global_emp_freqs[s];
            }
        }
        if (seq_type == SeqType::DNA && !force_f81) {
            // Reasonable neutral DNA initial exchangeability: slight ts/tv=2.0 starting guess
            // (completely unbiased analytical starting point, immediately optimized on the MSA).
            std::vector<double> r = {1.0, 2.0, 1.0, 1.0, 2.0, 1.0};
            models[p].init_gtr(4, freqs, r, rmode, cats);
        } else {
            models[p].init_f81(n_states, freqs, rmode, cats);
        }
    }
}

double PartitionModel::normalize_rate_mults(const Alignment& aln) {
    double total_w = 0.0;
    double weighted_sum = 0.0;
    for (size_t p = 0; p < models.size(); ++p) {
        double w = static_cast<double>(aln.partitions[p].raw_site_count);
        models[p].rate_mult = std::clamp(models[p].rate_mult, 0.02, 50.0);
        total_w += w;
        weighted_sum += w * models[p].rate_mult;
    }
    if (total_w <= 0.0 || weighted_sum <= 0.0) return 1.0;
    double mean = weighted_sum / total_w;
    for (size_t p = 0; p < models.size(); ++p) {
        models[p].rate_mult /= mean;
    }
    return mean;
}

}  // namespace arborml
