#pragma once

#include "types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace arborml {

struct PartitionInfo {
    std::string name;
    size_t raw_site_count = 0;      // total non-all-gap raw columns assigned
    size_t pat_start = 0;           // contiguous slice in compressed patterns [pat_start, pat_end)
    size_t pat_end = 0;
    std::vector<double> emp_freqs;  // smoothed empirical state frequencies (size n_states)
};

// Compressed alignment after exact-sequence deduplication and site-pattern compression.
struct Alignment {
    SeqType seq_type = SeqType::DNA;
    int n_states = 4;               // 4 for DNA, 20 for Protein
    size_t n_raw_taxa = 0;
    size_t n_raw_sites = 0;
    size_t n_eff_sites = 0;         // sum of weights (excluding all-gap sites)
    std::vector<std::string> raw_names;

    // Exact-sequence deduplication: groups[u] contains raw taxon indices identical to rep u.
    // Sorted deterministically by lexicographically smallest raw taxon name inside each group.
    size_t n_taxa = 0;              // unique sequences
    std::vector<std::vector<size_t>> dup_groups;
    std::vector<std::string> taxon_names;  // representative name for each unique taxon u

    // Unique site patterns sorted by (locus_id, state_column) for deterministic layout.
    size_t n_patterns = 0;
    std::vector<uint32_t> weights;          // length n_patterns
    std::vector<uint32_t> pat_locus;        // length n_patterns
    std::vector<uint8_t> pat_is_const;      // 1 if all non-ambiguous taxa share a single state
    // Encoded taxon-major? No: taxon u, pattern p -> mask_data[u * n_patterns + p] for DNA (uint16_t or uint8_t),
    // and for Protein exact state (0..19) or special ambig codes (>=20).
    // Wait: state_code:
    //   DNA: 0=A, 1=C, 2=G, 3=T, 4..14=IUPAC ambig, 15=unknown/gap (bitmask in dna_mask[code])
    //   Protein: 0..19=20 AAs, 20=B(D,N), 21=Z(E,Q), 22=J(I,L), 23=unknown/gap
    std::vector<uint8_t> data;              // size n_taxa * n_patterns, indexed [taxon * n_patterns + pat]

    // Partitions (always at least 1; if no loci.tsv, single partition "all")
    std::vector<PartitionInfo> partitions;
    std::vector<double> global_emp_freqs;

    static constexpr uint8_t dna_unknown_code() { return 15; }
    static constexpr uint8_t prot_unknown_code() { return 23; }
    uint8_t unknown_code() const { return seq_type == SeqType::DNA ? 15 : 23; }

    // Fill likelihood vector of length n_states for a given encoded state code.
    void fill_leaf_lik(uint8_t code, double* out) const;
    // Bitmask for DNA codes 0..15 (bit s set iff state s allowed).
    static uint8_t dna_mask(uint8_t code);
};

Alignment build_alignment(const RawMSA& msa, const std::vector<LocusDef>& loci, SeqType seq_type);

}  // namespace arborml
