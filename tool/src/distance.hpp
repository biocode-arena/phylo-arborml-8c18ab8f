#pragma once

#include "alignment.hpp"

#include <cstddef>
#include <vector>

namespace arborml {

enum class DistModel {
    Auto = 0,
    JC69 = 1,
    K2P = 2,
    F81 = 3,
    TN93 = 4,
    LogDet = 5,
    Poisson = 6
};

// Computes symmetric N x N corrected distance matrix (row-major, length n_taxa * n_taxa).
std::vector<double> compute_distance_matrix(const Alignment& aln, DistModel model, int threads);

}  // namespace arborml
