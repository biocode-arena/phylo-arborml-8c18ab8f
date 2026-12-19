#pragma once

#include "alignment.hpp"
#include "likelihood.hpp"
#include "model.hpp"
#include "tree.hpp"

namespace arborml {

struct SearchConfig {
    RateHetMode rate_mode = RateHetMode::Gamma4;
    bool auto_rate_het = true;     // AICc-gated upgrade from +G4 to +R4 (FreeRate4) or +G4+I
    double r4_penalty_mult = 1.0;  // Multiplier on exact AICc penalty (2*dk*n/(n-k-1))
    int n_cats = 4;
    bool use_pinv = false;
    bool opt_dna_freqs = true;
    bool enable_prot_gtr = true;
    double prot_gtr_kappa = 5.0;
    int prot_gtr_em_iters = 10;
    bool enable_spr = true;
    bool enable_ils = true;
    int threads = 1;
    uint64_t seed = 0x51A7C0DE20261219ULL;
};

struct SearchResult {
    UnrootedTree tree;
    PartitionModel model;
    double final_lnL = 0.0;
    bool used_prot_gtr = false;
};

SearchResult infer_tree_ml(const Alignment& aln, const SearchConfig& cfg);

}  // namespace arborml
