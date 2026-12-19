#include "alignment.hpp"
#include "io.hpp"
#include "optimize.hpp"
#include "tree.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::cerr << "Usage: arborml <msa.fasta> <out.nwk> <threads> [options]\n";
            return 2;
        }
        const std::string msa_path = argv[1];
        const std::string out_path = argv[2];
        int threads = std::max(1, std::atoi(argv[3]));

        arborml::SearchConfig cfg;
        cfg.threads = threads;
        bool verbose = false;
        double collapse_thresh = -1.0;

        for (int i = 4; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--no-spr") cfg.enable_spr = false;
            else if (arg == "--no-ils") cfg.enable_ils = false;
            else if (arg == "--no-prot-gtr") cfg.enable_prot_gtr = false;
            else if (arg == "--no-opt-freqs") cfg.opt_dna_freqs = false;
            else if (arg == "--freerate") { cfg.rate_mode = arborml::RateHetMode::FreeRate4; cfg.auto_rate_het = false; }
            else if (arg == "--no-auto-r4") cfg.auto_rate_het = false;
            else if (arg == "--r4-pen" && i + 1 < argc) cfg.r4_penalty_mult = std::atof(argv[++i]);
            else if (arg == "--no-gamma") { cfg.rate_mode = arborml::RateHetMode::None; cfg.n_cats = 1; cfg.auto_rate_het = false; }
            else if (arg == "--pinv") { cfg.use_pinv = true; cfg.auto_rate_het = false; }
            else if (arg == "--kappa" && i + 1 < argc) cfg.prot_gtr_kappa = std::atof(argv[++i]);
            else if (arg == "--collapse" && i + 1 < argc) collapse_thresh = std::atof(argv[++i]);
            else if (arg == "--verbose") verbose = true;
        }

        arborml::RawMSA raw = arborml::read_fasta(msa_path);
        auto loci = arborml::read_adjacent_loci(msa_path, raw.n_sites);
        arborml::SeqType st = arborml::detect_sequence_type(raw);
        arborml::Alignment aln = arborml::build_alignment(raw, loci, st);

        raw.seqs.clear();
        raw.seqs.shrink_to_fit();

        auto res = arborml::infer_tree_ml(aln, cfg);

        if (verbose) {
            std::cerr << std::fixed << std::setprecision(4)
                      << "seq_type=" << (st == arborml::SeqType::DNA ? "dna" : "protein")
                      << " raw_taxa=" << aln.n_raw_taxa
                      << " uniq_taxa=" << aln.n_taxa
                      << " sites=" << aln.n_eff_sites
                      << " pats=" << aln.n_patterns
                      << " parts=" << aln.partitions.size()
                      << " prot_gtr=" << (res.used_prot_gtr ? 1 : 0)
                      << " lnL=" << res.final_lnL
                      << " total_blen=" << res.tree.total_blen() << "\n";
            for (size_t p = 0; p < res.model.models.size(); ++p) {
                const auto& m = res.model.models[p];
                std::cerr << "  part[" << p << "] " << aln.partitions[p].name
                          << " mult=" << m.rate_mult
                          << " rmode=" << (m.rate_mode == arborml::RateHetMode::FreeRate4 ? "R4" : (m.rate_mode == arborml::RateHetMode::Gamma4 ? "G4" : "none"))
                          << " alpha=" << m.alpha
                          << " pinv=" << m.pinv
                          << " f81=" << (m.is_f81 ? 1 : 0);
                if (m.S == 4 && !m.is_f81) {
                    std::cerr << " R=[";
                    for (int k = 0; k < 6; ++k) {
                        if (k) std::cerr << ",";
                        std::cerr << m.R[k];
                    }
                    std::cerr << "]";
                }
                std::cerr << "\n";
            }
        }

        std::string nwk = res.tree.to_newick(aln, collapse_thresh);
        arborml::write_newick_file(out_path, nwk);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
