#include "alignment.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <numeric>
#include <unordered_map>

namespace arborml {

namespace {

// DNA codes:
// 0:A 1:C 2:G 3:T(U)
// 4:R(AG) 5:Y(CT) 6:S(CG) 7:W(AT) 8:K(GT) 9:M(AC)
// 10:B(CGT) 11:D(AGT) 12:H(ACT) 13:V(ACG)
// 14: unused reserved or N? Map all unknown/N/-/?/. to 15.
constexpr uint8_t kDnaMasks[16] = {
    0x1, 0x2, 0x4, 0x8,
    0x5, 0xA, 0x6, 0x9, 0xC, 0x3,
    0xE, 0xD, 0xB, 0x7, 0xF, 0xF
};

uint8_t encode_dna(char c) {
    switch (c) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T':
        case 'U': return 3;
        case 'R': return 4;
        case 'Y': return 5;
        case 'S': return 6;
        case 'W': return 7;
        case 'K': return 8;
        case 'M': return 9;
        case 'B': return 10;
        case 'D': return 11;
        case 'H': return 12;
        case 'V': return 13;
        default: return 15;
    }
}

// Protein alphabet: ARNDCQEGHILKMFPSTWYV (standard 20)
uint8_t encode_protein(char c) {
    switch (c) {
        case 'A': return 0;
        case 'R': return 1;
        case 'N': return 2;
        case 'D': return 3;
        case 'C': return 4;
        case 'Q': return 5;
        case 'E': return 6;
        case 'G': return 7;
        case 'H': return 8;
        case 'I': return 9;
        case 'L': return 10;
        case 'K': return 11;
        case 'M': return 12;
        case 'F': return 13;
        case 'P': return 14;
        case 'S': return 15;
        case 'T': return 16;
        case 'W': return 17;
        case 'Y': return 18;
        case 'V': return 19;
        case 'B': return 20;  // D or N
        case 'Z': return 21;  // E or Q
        case 'J': return 22;  // I or L
        default: return 23;   // X, -, ?, ., *, U, O, etc.
    }
}

void add_ambig_counts(SeqType st, uint8_t code, double weight, std::vector<double>& counts) {
    if (st == SeqType::DNA) {
        if (code < 4) {
            counts[code] += weight;
        } else if (code < 14) {
            uint8_t m = kDnaMasks[code];
            int pop = __builtin_popcount(m);
            double share = weight / static_cast<double>(pop);
            for (int s = 0; s < 4; ++s) {
                if (m & (1u << s)) counts[s] += share;
            }
        }
    } else {
        if (code < 20) {
            counts[code] += weight;
        } else if (code == 20) {
            counts[3] += 0.5 * weight;
            counts[2] += 0.5 * weight;
        } else if (code == 21) {
            counts[6] += 0.5 * weight;
            counts[5] += 0.5 * weight;
        } else if (code == 22) {
            counts[9] += 0.5 * weight;
            counts[10] += 0.5 * weight;
        }
    }
}

std::vector<double> normalize_freqs(const std::vector<double>& counts, int n_states) {
    double total = 0.0;
    for (double c : counts) total += c;
    std::vector<double> f(n_states, 1.0 / n_states);
    if (total > 0.0) {
        // Small Dirichlet smoothing floor so frequencies remain strictly positive for eigendecomposition
        const double pseudo = 1e-3;
        double denom = total + pseudo * n_states;
        for (int s = 0; s < n_states; ++s) {
            f[s] = std::max(1e-4, (counts[s] + pseudo) / denom);
        }
        double sum = 0.0;
        for (double v : f) sum += v;
        for (double& v : f) v /= sum;
    }
    return f;
}

}  // namespace

uint8_t Alignment::dna_mask(uint8_t code) {
    return kDnaMasks[code & 15];
}

void Alignment::fill_leaf_lik(uint8_t code, double* out) const {
    if (seq_type == SeqType::DNA) {
        uint8_t m = kDnaMasks[code & 15];
        out[0] = (m & 1u) ? 1.0 : 0.0;
        out[1] = (m & 2u) ? 1.0 : 0.0;
        out[2] = (m & 4u) ? 1.0 : 0.0;
        out[3] = (m & 8u) ? 1.0 : 0.0;
    } else {
        if (code < 20) {
            std::memset(out, 0, 20 * sizeof(double));
            out[code] = 1.0;
        } else if (code == 20) {
            std::memset(out, 0, 20 * sizeof(double));
            out[2] = 1.0;
            out[3] = 1.0;
        } else if (code == 21) {
            std::memset(out, 0, 20 * sizeof(double));
            out[5] = 1.0;
            out[6] = 1.0;
        } else if (code == 22) {
            std::memset(out, 0, 20 * sizeof(double));
            out[9] = 1.0;
            out[10] = 1.0;
        } else {
            for (int s = 0; s < 20; ++s) out[s] = 1.0;
        }
    }
}

Alignment build_alignment(const RawMSA& msa, const std::vector<LocusDef>& loci, SeqType seq_type) {
    Alignment aln;
    aln.seq_type = seq_type;
    aln.n_states = (seq_type == SeqType::DNA) ? 4 : 20;
    aln.n_raw_taxa = msa.names.size();
    aln.n_raw_sites = msa.n_sites;
    aln.raw_names = msa.names;

    // 1. Deterministic sequence deduplication (exact encoded sequence equality).
    // Sort raw indices by taxon name first so canonical representatives are independent of input row order.
    std::vector<size_t> order(aln.n_raw_taxa);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return msa.names[a] < msa.names[b];
    });

    std::vector<std::string> enc_seqs(aln.n_raw_taxa);
    for (size_t i = 0; i < aln.n_raw_taxa; ++i) {
        const std::string& raw = msa.seqs[i];
        std::string& enc = enc_seqs[i];
        enc.resize(aln.n_raw_sites);
        if (seq_type == SeqType::DNA) {
            for (size_t j = 0; j < aln.n_raw_sites; ++j) enc[j] = static_cast<char>(encode_dna(raw[j]));
        } else {
            for (size_t j = 0; j < aln.n_raw_sites; ++j) enc[j] = static_cast<char>(encode_protein(raw[j]));
        }
    }

    std::unordered_map<std::string, size_t> seq_to_group;
    seq_to_group.reserve(aln.n_raw_taxa * 2);
    std::vector<size_t> rep_raw_idx;
    for (size_t raw_i : order) {
        auto it = seq_to_group.find(enc_seqs[raw_i]);
        if (it == seq_to_group.end()) {
            size_t gid = aln.dup_groups.size();
            seq_to_group.emplace(enc_seqs[raw_i], gid);
            aln.dup_groups.push_back({raw_i});
            aln.taxon_names.push_back(msa.names[raw_i]);
            rep_raw_idx.push_back(raw_i);
        } else {
            aln.dup_groups[it->second].push_back(raw_i);
        }
    }
    aln.n_taxa = rep_raw_idx.size();

    // 2. Map every column to a locus ID.
    std::vector<int32_t> col_locus(aln.n_raw_sites, -1);
    std::vector<std::string> locus_names;
    if (loci.empty()) {
        std::fill(col_locus.begin(), col_locus.end(), 0);
        locus_names.push_back("all");
    } else {
        for (size_t li = 0; li < loci.size(); ++li) {
            for (size_t j = loci[li].start_0; j <= loci[li].end_0; ++j) {
                if (col_locus[j] == -1) col_locus[j] = static_cast<int32_t>(li);
            }
            locus_names.push_back(loci[li].name);
        }
        bool has_unassigned = false;
        for (size_t j = 0; j < aln.n_raw_sites; ++j) {
            if (col_locus[j] == -1) {
                has_unassigned = true;
                col_locus[j] = static_cast<int32_t>(locus_names.size());
            }
        }
        if (has_unassigned) {
            locus_names.push_back("unassigned");
        }
    }

    // Compact locus IDs to non-empty loci only (preserving deterministic order).
    const size_t n_raw_loci = locus_names.size();
    std::vector<uint32_t> locus_nonempty(n_raw_loci, 0);
    const uint8_t unk = aln.unknown_code();

    // 3. Compress identical (locus_id, column) patterns, skipping all-unknown columns.
    struct PatEntry {
        uint32_t locus;
        std::string col;
        uint32_t weight;
    };
    struct PatKeyHash {
        size_t operator()(const std::pair<uint32_t, std::string>& k) const noexcept {
            size_t h = std::hash<std::string>{}(k.second);
            h ^= static_cast<size_t>(k.first) * 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };

    std::unordered_map<std::pair<uint32_t, std::string>, uint32_t, PatKeyHash> pat_map;
    pat_map.reserve(aln.n_raw_sites * 2);
    std::vector<PatEntry> entries;
    entries.reserve(aln.n_raw_sites);

    std::string col_buf(aln.n_taxa, 0);
    for (size_t j = 0; j < aln.n_raw_sites; ++j) {
        bool all_unk = true;
        for (size_t u = 0; u < aln.n_taxa; ++u) {
            uint8_t code = static_cast<uint8_t>(enc_seqs[rep_raw_idx[u]][j]);
            col_buf[u] = static_cast<char>(code);
            if (code != unk) all_unk = false;
        }
        if (all_unk) continue;
        uint32_t loc = static_cast<uint32_t>(col_locus[j]);
        locus_nonempty[loc] = 1;
        std::pair<uint32_t, std::string> key{loc, col_buf};
        auto it = pat_map.find(key);
        if (it == pat_map.end()) {
            uint32_t pid = static_cast<uint32_t>(entries.size());
            pat_map.emplace(std::move(key), pid);
            entries.push_back(PatEntry{loc, col_buf, 1});
        } else {
            entries[it->second].weight += 1;
        }
    }

    // Remap non-empty loci to contiguous 0..P-1
    std::vector<int32_t> locus_remap(n_raw_loci, -1);
    std::vector<PartitionInfo> parts;
    for (size_t li = 0; li < n_raw_loci; ++li) {
        if (locus_nonempty[li]) {
            locus_remap[li] = static_cast<int32_t>(parts.size());
            PartitionInfo p;
            p.name = locus_names[li];
            parts.push_back(std::move(p));
        }
    }
    if (parts.empty()) {
        // Completely gapped alignment fallback: keep one synthetic unknown pattern so pipeline stays valid.
        PartitionInfo p;
        p.name = "all";
        p.raw_site_count = 0;
        p.pat_start = 0;
        p.pat_end = 0;
        p.emp_freqs.assign(aln.n_states, 1.0 / aln.n_states);
        aln.partitions.push_back(std::move(p));
        aln.global_emp_freqs.assign(aln.n_states, 1.0 / aln.n_states);
        return aln;
    }

    for (auto& e : entries) {
        e.locus = static_cast<uint32_t>(locus_remap[e.locus]);
    }
    // Sort deterministically by (locus, column bytes)
    std::sort(entries.begin(), entries.end(), [](const PatEntry& a, const PatEntry& b) {
        if (a.locus != b.locus) return a.locus < b.locus;
        return a.col < b.col;
    });

    aln.n_patterns = entries.size();
    aln.weights.resize(aln.n_patterns);
    aln.pat_locus.resize(aln.n_patterns);
    aln.pat_is_const.assign(aln.n_patterns, 0);
    aln.data.resize(aln.n_taxa * aln.n_patterns);

    std::vector<double> global_counts(aln.n_states, 0.0);
    std::vector<std::vector<double>> part_counts(parts.size(), std::vector<double>(aln.n_states, 0.0));
    for (auto& p : parts) p.pat_start = aln.n_patterns;

    for (size_t pid = 0; pid < aln.n_patterns; ++pid) {
        const PatEntry& e = entries[pid];
        aln.weights[pid] = e.weight;
        aln.pat_locus[pid] = e.locus;
        aln.n_eff_sites += e.weight;
        parts[e.locus].raw_site_count += e.weight;
        if (pid < parts[e.locus].pat_start) parts[e.locus].pat_start = pid;
        parts[e.locus].pat_end = pid + 1;

        int first_state = -1;
        bool is_const = true;
        for (size_t u = 0; u < aln.n_taxa; ++u) {
            uint8_t code = static_cast<uint8_t>(e.col[u]);
            aln.data[u * aln.n_patterns + pid] = code;
            add_ambig_counts(seq_type, code, static_cast<double>(e.weight), global_counts);
            add_ambig_counts(seq_type, code, static_cast<double>(e.weight), part_counts[e.locus]);
            if (is_const && code != unk) {
                if ((seq_type == SeqType::DNA && code < 4) || (seq_type == SeqType::Protein && code < 20)) {
                    if (first_state == -1) first_state = code;
                    else if (first_state != code) is_const = false;
                } else {
                    is_const = false;
                }
            }
        }
        aln.pat_is_const[pid] = is_const ? 1 : 0;
    }

    aln.global_emp_freqs = normalize_freqs(global_counts, aln.n_states);
    for (size_t pi = 0; pi < parts.size(); ++pi) {
        parts[pi].emp_freqs = normalize_freqs(part_counts[pi], aln.n_states);
    }
    aln.partitions = std::move(parts);
    return aln;
}

}  // namespace arborml
