#pragma once

#include "alignment.hpp"
#include "model.hpp"
#include "tree.hpp"

#include <cstdint>
#include <vector>

namespace arborml {

struct SPRCandidate {
    int y = -1;
    int z = -1;
    double t_yz = 0.0;
    double t_xp = 0.0;
    double est_lnL = 0.0;
};

class LikelihoodEngine {
public:
    LikelihoodEngine(const Alignment& aln, UnrootedTree& tree, const PartitionModel& model, int threads);

    void set_threads(int threads);
    void invalidate_all();
    void invalidate_part(size_t p_idx);
    // Call after changing branch length of edge (u, v)
    void invalidate_edge(int u, int v);
    // Call after modifying internal node u's topology/neighbors
    void invalidate_around(int u);

    // Total tree log-likelihood (uses edge (root, root_nbr) lazily).
    double compute_lnL();

    // Evaluate lnL, d1, d2 wrt branch length t on edge (u, v) using cached directional CLVs.
    void edge_derivatives(int u, int v, double t, double& lnL, double& d1, double& d2);

    // Same for partition p only (wrt t_branch = tree edge length, NOT t_eff).
    void edge_derivatives_part(int u, int v, double t, size_t part_idx, double& lnL, double& d1, double& d2);

    // Optimize single branch length of edge (u, v) via safeguarded Newton-Raphson + Brent fallback.
    // Returns optimized lnL.
    double optimize_edge(int u, int v, double& t_out, double tol = 1e-4, int max_iter = 12);

    // Full sweep over all edges optimizing branch lengths (optionally multiple rounds).
    double optimize_all_branches(int max_rounds = 4, double lnL_tol = 1e-3);

    // Optimize single edge connecting two already-prepared CLV buffers (plus scales).
    // If leaf_x >= 0, side 1 is a leaf rather than clv1.
    double optimize_virtual_edge(const double* clv0, const int32_t* sc0,
                                 const double* clv1, const int32_t* sc1, int leaf_x,
                                 double t_init, double& t_out, double tol = 5e-4, int max_iter = 8);

    // Evaluate best NNI configuration on internal edge (u, v) without mutating tree.
    // Returns best config (0=current, 1=swap(b,c), 2=swap(b,d)), best lnL, and optimized t_uv.
    int eval_nni(int u, int v, double& out_best_lnL, double& out_best_t,
                 double min_gain = 1e-3, int max_iter = 6);

    // Apply NNI swap (config 1 or 2) on edge (u, v) and optionally polish 5 local branches.
    void apply_nni(int u, int v, int config, double new_t_uv);

    // Fast SPR search for pruning subtree x from internal parent p (connecting x, a, b).
    // Returns true if an improving regraft move was applied; updates cur_lnL.
    bool spr_prune_and_search(int x, int p, int max_radius, double& cur_lnL,
                              int stage2_top_k = 3, double min_gain = 1e-3);

    // Accumulate exact EM expected transition counts E[N_ij] (S x S) and dwelling times E[T_i] (S)
    // across all edges for partition p (for GTR / GTR20 exchangeability estimation).
    void accumulate_em_counts(size_t part_idx, std::vector<double>& E_N, std::vector<double>& E_T);

    // Ensure internal node u's CLV faces neighbor target_v (iteratively).
    void ensure_clv(int u, int target_v);

    // Direct access to partition model for parameter updates (caller must call invalidate_all()).
    const Alignment& aln() const { return aln_; }
    const PartitionModel& model() const { return model_; }
    UnrootedTree& tree() { return tree_; }
    int threads() const { return threads_; }

    // Precompute per-site constant-state lookup (-1 if non-constant, else state 0..S-1)
    int n_cats() const { return K_; }

    // Reallocate internal buffers if model n_cats changed (e.g. switching K=1 -> K=4).
    void sync_model_dims();

private:
    const Alignment& aln_;
    UnrootedTree& tree_;
    const PartitionModel& model_;
    int threads_ = 1;
    int S_ = 4;
    int K_ = 4;
    size_t n_pat_ = 0;
    size_t n_int_ = 0;
    size_t n_parts_ = 1;
    size_t pat_stride_ = 16;   // K * S
    size_t node_stride_ = 0;   // n_pat * K * S

    // Constant-site exact state (-1 if variable/ambiguous, else 0..S-1) for +I support
    std::vector<int8_t> const_state_;

    // Oriented CLV cache: 1 buffer per internal node (index = node_id - n_taxa)
    // Per-partition direction array avoids O(P^2) recomputation when tuning a single locus in supermatrices.
    std::vector<int8_t> clv_dir_;                  // P * (n_taxa - 2), indexed [p * n_int + (u - n_taxa)]
    std::vector<double> clv_buf_;                  // (n_taxa - 2) * node_stride_
    std::vector<int32_t> scale_buf_;               // (n_taxa - 2) * n_pat_

    void ensure_clv_range(int u, int target_v, size_t p_lo, size_t p_hi);
    void compute_clv_part_into(int c0, double t0, int c1, double t1,
                               const double* buf0, const int32_t* sc0,
                               const double* buf1, const int32_t* sc1,
                               size_t p_idx, double* out_buf, int32_t* out_sc) const;
    void combine_part(size_t p_idx, const double* buf0, const int32_t* sc0, int leaf0, double t0,
                      const double* buf1, const int32_t* sc1, int leaf1, double t1,
                      double* out_buf, int32_t* out_sc) const;

    // Pre-allocated scratch buffers for NNI and SPR (reused across calls)
    std::vector<double> tmp_u_, tmp_v_, tmp_parent_, spr_x_, spr_px_;
    std::vector<int32_t> sc_u_, sc_v_, sc_parent_, sc_x_, sc_px_;
    std::vector<std::vector<double>> spr_stack_;
    std::vector<std::vector<int32_t>> spr_sc_stack_;

    // Precompute pi * P(t_xp) * spr_x_ (or leaf_px table) for ultra-fast fused SPR Stage-1 scoring.
    double fused_spr_score(const double* buf0, const int32_t* sc0, double t0,
                           const double* buf1, const int32_t* sc1, int leaf1, double t1,
                           const double* px_buf, const int32_t* px_sc, int leaf_x, double t_xp) const;

    // Per-thread reduction buffers
    std::vector<double> thr_lnL_, thr_d1_, thr_d2_;

    void compute_clv_into(int c0, double t0, int c1, double t1,
                          const double* buf0, const int32_t* sc0,
                          const double* buf1, const int32_t* sc1,
                          double* out_buf, int32_t* out_sc) const;

    void combine_buffers(const double* buf0, const int32_t* sc0, int leaf0, double t0,
                         const double* buf1, const int32_t* sc1, int leaf1, double t1,
                         double* out_buf, int32_t* out_sc) const;

    void edge_derivs_buffers(const double* buf0, const int32_t* sc0, int leaf0,
                             const double* buf1, const int32_t* sc1, int leaf1,
                             double t, size_t p_lo, size_t p_hi,
                             double& lnL, double& d1, double& d2) const;

    const double* node_clv(int u) const {
        return clv_buf_.data() + static_cast<size_t>(u - tree_.n_taxa) * node_stride_;
    }
    const int32_t* node_scale(int u) const {
        return scale_buf_.data() + static_cast<size_t>(u - tree_.n_taxa) * n_pat_;
    }
    double* node_clv_mut(int u) {
        return clv_buf_.data() + static_cast<size_t>(u - tree_.n_taxa) * node_stride_;
    }
    int32_t* node_scale_mut(int u) {
        return scale_buf_.data() + static_cast<size_t>(u - tree_.n_taxa) * n_pat_;
    }

    void invalidate_directed(int start_node, int from_neighbor);
    void ensure_spr_stack_depth(size_t depth);
};

}  // namespace arborml
