#pragma once

#include "alignment.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace arborml {

// Strictly binary unrooted tree for n_taxa >= 3:
// - Nodes 0 .. n_taxa - 1 are leaves (degree 1, nbr[0] = neighbor, nbr[1] = nbr[2] = -1)
// - Nodes n_taxa .. 2*n_taxa - 3 are internal nodes (degree 3)
struct UnrootedTree {
    int n_taxa = 0;
    int n_nodes = 0;
    std::vector<std::array<int, 3>> nbr;
    std::vector<std::array<int, 3>> slot;  // slot[u][k] = port index in nbr[u][k] pointing back to u
    std::vector<std::array<double, 3>> blen;

    void init_empty(int n_leaves);
    void connect(int u, int su, int v, int sv, double len);
    int find_slot(int u, int target) const;
    double get_blen(int u, int v) const;
    void set_blen(int u, int v, double len);
    double total_blen() const;

    // Build exact BioNJ tree (Gascuel 1997) from symmetric distance matrix D (n x n).
    static UnrootedTree build_bionj(const std::vector<double>& D, int n_taxa);

    // Build deterministic neighbor-joining (with exact RapidNJ-style sorted row bound for large n).
    static UnrootedTree build_rapidnj(const std::vector<double>& D, int n_taxa);

    // Verify tree invariants (debug / safety check).
    bool validate() const;

    // Serialize to Newick, expanding duplicate groups into zero-length polytomies (or sister leaves for pairs)
    // and optionally collapsing strictly zero-length internal edges (<= collapse_thresh).
    std::string to_newick(const Alignment& aln, double collapse_thresh = -1.0) const;
};

}  // namespace arborml
