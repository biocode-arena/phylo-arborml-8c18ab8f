#pragma once

#include "alignment.hpp"

#include <vector>

namespace arborml {

enum class RateHetMode {
    Gamma4 = 0,
    FreeRate4 = 1,
    None = 2
};

struct SubModel {
    int S = 4;                  // 4 (DNA) or 20 (Protein)
    bool is_f81 = false;        // Fast analytical O(S) path when all exchangeabilities are 1.0
    std::vector<double> pi;     // length S, sum == 1, strictly positive
    std::vector<double> R;      // length S*(S-1)/2 upper triangle symmetric exchangeabilities

    double f81_mu = 1.0;        // 1 / (1 - sum pi_i^2)
    double norm_rate = 1.0;     // unnormalized rate -sum pi_i Q_ii before scaling

    // Eigendecomposition of A = D_pi^{1/2} Q D_pi^{-1/2} = V diag(evals) V^T
    // P(t) = P_left diag(exp(evals * t)) P_right
    std::vector<double> evals;   // length S
    std::vector<double> p_left;  // S x S row-major: p_left[i*S + m] = V[i][m] / sqrt(pi[i])
    std::vector<double> p_right; // S x S row-major: p_right[m*S + j] = V[j][m] * sqrt(pi[j])

    // Rate heterogeneity
    RateHetMode rate_mode = RateHetMode::Gamma4;
    int n_cats = 4;
    double alpha = 1.0;
    std::vector<double> cat_rates;    // length n_cats, weighted mean == 1.0
    std::vector<double> cat_weights;  // length n_cats, sum == 1.0
    double pinv = 0.0;                // proportion of invariant sites [0, 0.9]
    double rate_mult = 1.0;           // partition rate multiplier

    void init_f81(int n_states, const std::vector<double>& freqs, RateHetMode rmode, int cats = 4);
    void init_gtr(int n_states, const std::vector<double>& freqs, const std::vector<double>& exch,
                  RateHetMode rmode, int cats = 4);
    void update_eigen();
    void update_gamma_rates();
    void normalize_freerates();

    // Index in upper-triangular R for i < j
    static int r_index(int i, int j, int S) {
        return i * S - (i * (i + 1)) / 2 + (j - i - 1);
    }

    // Compute transition matrix P(t_eff) (and optionally first/second derivatives wrt t_eff)
    // for a given rate category k. out_P must hold S*S doubles (row-major).
    void build_P(double t_branch, int k, double* out_P, double* out_dP = nullptr,
                 double* out_d2P = nullptr) const;

    // Precompute P(t) * leaf_lik[code] for every encoded symbol code:
    //   DNA: 16 codes -> out[code * 4 + s]
    //   Protein: 24 codes -> out[code * 20 + s]
    // Also optional dP/d2P leaf tables (wrt t_branch, already including rate_k * rate_mult).
    void build_leaf_P(double t_branch, int k, double* out_leaf_P,
                      double* out_leaf_dP = nullptr, double* out_leaf_d2P = nullptr) const;
};

struct PartitionModel {
    int n_states = 4;
    SeqType seq_type = SeqType::DNA;
    std::vector<SubModel> models;  // one per partition in Alignment::partitions

    void init_default(const Alignment& aln, RateHetMode rmode, int cats = 4, bool force_f81 = false);
    // Renormalize partition rate multipliers so site-weighted mean is 1.0; returns global scale factor.
    double normalize_rate_mults(const Alignment& aln);
};

// Pure C++ symmetric matrix eigendecomposition (cyclic Jacobi), deterministic order (descending evals).
void jacobi_eigen_symmetric(int n, const double* A_in, double* evals_out, double* evecs_out);

// Pure C++ discrete Gamma category rates (Yang 1994 mean-of-quartile formula).
void compute_gamma_rates(double alpha, int K, std::vector<double>& rates_out);

}  // namespace arborml
