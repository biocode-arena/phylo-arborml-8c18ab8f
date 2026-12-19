#include "optimize.hpp"
#include "distance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <vector>

namespace arborml {

namespace {

// Deterministic 1D Brent maximization over [a, b] (pure C++ standard implementation).
template <typename Fn>
double brent_max(double a, double b, double x_init, double tol, int max_iter, Fn&& fn, double& f_best) {
    constexpr double CGOLD = 0.3819660112501051;
    constexpr double ZEPS = 1e-10;
    double x = std::clamp(x_init, a, b);
    double w = x, v = x;
    double fx = fn(x);
    double fw = fx, fv = fx;
    double d = 0.0, e = 0.0;

    for (int iter = 0; iter < max_iter; ++iter) {
        double xm = 0.5 * (a + b);
        double tol1 = tol * std::fabs(x) + ZEPS;
        double tol2 = 2.0 * tol1;
        if (std::fabs(x - xm) <= tol2 - 0.5 * (b - a)) break;

        bool use_golden = true;
        double u = 0.0;
        if (std::fabs(e) > tol1) {
            double r = (x - w) * (fx - fv);
            double q = (x - v) * (fx - fw);
            double p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if (q > 0.0) p = -p;
            q = std::fabs(q);
            double etemp = e;
            e = d;
            if (std::fabs(p) < std::fabs(0.5 * q * etemp) && p > q * (a - x) && p < q * (b - x)) {
                d = p / q;
                u = x + d;
                if (u - a < tol2 || b - u < tol2) d = (xm - x >= 0.0) ? tol1 : -tol1;
                use_golden = false;
            }
        }
        if (use_golden) {
            e = (x >= xm) ? (a - x) : (b - x);
            d = CGOLD * e;
        }
        u = (std::fabs(d) >= tol1) ? (x + d) : (x + (d >= 0.0 ? tol1 : -tol1));
        u = std::clamp(u, a, b);
        double fu = fn(u);
        if (fu >= fx) {
            if (u >= x) a = x;
            else b = x;
            v = w; fv = fw;
            w = x; fw = fx;
            x = u; fx = fu;
        } else {
            if (u < x) a = u;
            else b = u;
            if (fu >= fw || w == x) {
                v = w; fv = fw;
                w = u; fw = fu;
            } else if (fu >= fv || v == x || v == w) {
                v = u; fv = fu;
            }
        }
    }
    f_best = fx;
    return x;
}

std::vector<std::pair<int, int>> collect_internal_edges(const UnrootedTree& tree) {
    std::vector<std::pair<int, int>> edges;
    if (tree.n_taxa < 4) return edges;
    edges.reserve(tree.n_taxa - 3);
    for (int u = tree.n_taxa; u < tree.n_nodes; ++u) {
        for (int k = 0; k < 3; ++k) {
            int v = tree.nbr[u][k];
            if (v >= tree.n_taxa && v > u) {
                edges.emplace_back(u, v);
            }
        }
    }
    std::sort(edges.begin(), edges.end());
    return edges;
}

std::vector<std::pair<int, int>> collect_all_directed_prune_edges(const UnrootedTree& tree) {
    // Each internal edge (u, v) can be pruned from u or from v; each leaf edge (leaf, p) can be pruned from p.
    std::vector<std::pair<int, int>> out;
    if (tree.n_taxa < 4) return out;
    out.reserve(3 * tree.n_taxa - 6);
    for (int x = 0; x < tree.n_nodes; ++x) {
        int deg = (x < tree.n_taxa) ? 1 : 3;
        for (int k = 0; k < deg; ++k) {
            int p = tree.nbr[x][k];
            if (p >= tree.n_taxa) {
                out.emplace_back(x, p);
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

double run_nni_search(LikelihoodEngine& eng, double& cur_lnL, int max_rounds, bool polish_local,
                      double min_gain = 1e-3) {
    UnrootedTree& tree = eng.tree();
    if (tree.n_taxa < 4) return cur_lnL;

    // Track active internal edges canonically (min(u,v), max(u,v)).
    auto init_edges = collect_internal_edges(tree);
    if (init_edges.empty()) return cur_lnL;

    auto edge_key = [](int u, int v) -> uint64_t {
        uint64_t a = static_cast<uint64_t>(std::min(u, v));
        uint64_t b = static_cast<uint64_t>(std::max(u, v));
        return (a << 32) | b;
    };

    for (int round = 0; round < max_rounds; ++round) {
        int accepted = 0;
        auto edges = collect_internal_edges(tree);
        for (const auto& [u, v] : edges) {
            // Confirm edge still exists (previous swap might have rewired u-v? No, NNI keeps u-v!).
            if (tree.find_slot(u, v) < 0) continue;
            double best_lnL = 0.0, best_t = 0.0;
            int cfg = eng.eval_nni(u, v, best_lnL, best_t, min_gain, 5);
            if (cfg != 0) {
                eng.apply_nni(u, v, cfg, best_t);
                cur_lnL = best_lnL;
                ++accepted;
                if (polish_local) {
                    double tp = 0.0;
                    for (int k = 0; k < 3; ++k) {
                        int nb = tree.nbr[u][k];
                        if (nb != v) cur_lnL = eng.optimize_edge(u, nb, tp, 5e-3, 5);
                    }
                    for (int k = 0; k < 3; ++k) {
                        int nb = tree.nbr[v][k];
                        if (nb != u) cur_lnL = eng.optimize_edge(v, nb, tp, 5e-3, 5);
                    }
                    cur_lnL = eng.optimize_edge(u, v, tp, 5e-3, 5);
                }
            }
        }
        (void)edge_key;
        if (accepted == 0) break;
        if (round + 1 < max_rounds) {
            cur_lnL = eng.optimize_all_branches(1, 1e-2);
        }
    }
    return cur_lnL;
}

double run_spr_search(LikelihoodEngine& eng, double& cur_lnL, int max_radius, int max_rounds,
                      int stage2_top_k, double min_gain = 2e-3) {
    UnrootedTree& tree = eng.tree();
    if (tree.n_taxa < 5) return cur_lnL;

    for (int round = 0; round < max_rounds; ++round) {
        int accepted = 0;
        auto prune_list = collect_all_directed_prune_edges(tree);
        for (const auto& [x, p] : prune_list) {
            if (tree.find_slot(x, p) < 0) continue;
            if (eng.spr_prune_and_search(x, p, max_radius, cur_lnL, stage2_top_k, min_gain)) {
                ++accepted;
            }
        }
        if (accepted == 0) break;
        cur_lnL = eng.optimize_all_branches(2, 1e-2);
        run_nni_search(eng, cur_lnL, 3, true, min_gain);
    }
    return cur_lnL;
}

double optimize_submodel_params(LikelihoodEngine& eng, PartitionModel& model, size_t p_idx,
                                bool opt_gtr, bool opt_freqs, bool opt_rate_het, bool opt_pinv) {
    auto& mod = model.models[p_idx];
    const auto& aln = eng.aln();
    if (aln.partitions[p_idx].pat_start >= aln.partitions[p_idx].pat_end) {
        return eng.compute_lnL();
    }

    const int u = (eng.tree().n_taxa >= 3) ? eng.tree().n_taxa : 0;
    const int v = eng.tree().nbr[u][0];
    const double t_uv = eng.tree().blen[u][0];

    auto eval_part = [&]() -> double {
        eng.invalidate_part(p_idx);
        double lnL = 0.0, d1 = 0.0, d2 = 0.0;
        eng.edge_derivatives_part(u, v, t_uv, p_idx, lnL, d1, d2);
        return lnL;
    };

    double cur = eval_part();

    // 1. Optimize DNA GTR exchangeabilities (holding R[5] = R_GT = 1.0) in log space
    if (opt_gtr && mod.S == 4 && !mod.is_f81) {
        double fbest = cur;
        for (int i = 0; i < 5; ++i) {
            double old_log_r = std::log(std::clamp(mod.R[i], 1e-3, 100.0));
            double best_log_r = brent_max(
                std::log(0.01), std::log(50.0), old_log_r, 0.02, 14,
                [&](double lr) {
                    mod.R[i] = std::exp(lr);
                    mod.update_eigen();
                    return eval_part();
                },
                fbest);
            if (fbest > cur) {
                mod.R[i] = std::exp(best_log_r);
                cur = fbest;
            } else {
                mod.R[i] = std::exp(old_log_r);
            }
            mod.update_eigen();
        }
    }

    // 2. Optimize DNA stationary frequencies in log-ratio space (relative to T)
    if (opt_freqs && mod.S == 4) {
        double fbest = cur;
        double base_pi3 = std::max(1e-4, mod.pi[3]);
        for (int i = 0; i < 3; ++i) {
            std::vector<double> old_pi = mod.pi;
            double old_lr = std::log(std::max(1e-4, mod.pi[i]) / base_pi3);
            double best_lr = brent_max(
                old_lr - 1.5, old_lr + 1.5, old_lr, 0.02, 12,
                [&](double lr) {
                    double v_i = std::exp(lr) * base_pi3;
                    mod.pi = old_pi;
                    mod.pi[i] = v_i;
                    double sum = 0.0;
                    for (int s = 0; s < 4; ++s) {
                        mod.pi[s] = std::max(1e-3, mod.pi[s]);
                        sum += mod.pi[s];
                    }
                    for (int s = 0; s < 4; ++s) mod.pi[s] /= sum;
                    mod.update_eigen();
                    return eval_part();
                },
                fbest);
            if (fbest > cur) {
                double v_i = std::exp(best_lr) * base_pi3;
                mod.pi = old_pi;
                mod.pi[i] = v_i;
                double sum = 0.0;
                for (int s = 0; s < 4; ++s) {
                    mod.pi[s] = std::max(1e-3, mod.pi[s]);
                    sum += mod.pi[s];
                }
                for (int s = 0; s < 4; ++s) mod.pi[s] /= sum;
                cur = fbest;
                base_pi3 = std::max(1e-4, mod.pi[3]);
            } else {
                mod.pi = old_pi;
            }
            mod.update_eigen();
        }
    }

    // 3. Optimize rate heterogeneity
    if (opt_rate_het && mod.n_cats > 1) {
        if (mod.rate_mode == RateHetMode::Gamma4) {
            double old_la = std::log(std::clamp(mod.alpha, 0.02, 50.0));
            double fbest = cur;
            double best_la = brent_max(
                std::log(0.03), std::log(50.0), old_la, 0.02, 18,
                [&](double la) {
                    mod.alpha = std::exp(la);
                    mod.update_gamma_rates();
                    return eval_part();
                },
                fbest);
            if (fbest > cur) {
                mod.alpha = std::exp(best_la);
                cur = fbest;
            } else {
                mod.alpha = std::exp(old_la);
            }
            mod.update_gamma_rates();
        } else if (mod.rate_mode == RateHetMode::FreeRate4) {
            // Coordinate ascent on log-rates and log-weights, renormalized to mean 1.0
            for (int k = 0; k < mod.n_cats; ++k) {
                auto old_r = mod.cat_rates;
                double old_lr = std::log(std::max(1e-4, mod.cat_rates[k]));
                double fbest = cur;
                double best_lr = brent_max(
                    std::log(1e-3), std::log(25.0), old_lr, 0.03, 12,
                    [&](double lr) {
                        mod.cat_rates = old_r;
                        mod.cat_rates[k] = std::exp(lr);
                        mod.normalize_freerates();
                        return eval_part();
                    },
                    fbest);
                if (fbest > cur) {
                    mod.cat_rates = old_r;
                    mod.cat_rates[k] = std::exp(best_lr);
                    mod.normalize_freerates();
                    cur = fbest;
                } else {
                    mod.cat_rates = old_r;
                }
            }
            for (int k = 0; k < mod.n_cats; ++k) {
                auto old_w = mod.cat_weights;
                auto old_r = mod.cat_rates;
                double old_lw = std::log(std::max(1e-3, mod.cat_weights[k]));
                double fbest = cur;
                double best_lw = brent_max(
                    std::log(0.01), std::log(10.0), old_lw, 0.03, 10,
                    [&](double lw) {
                        mod.cat_weights = old_w;
                        mod.cat_rates = old_r;
                        mod.cat_weights[k] = std::exp(lw);
                        mod.normalize_freerates();
                        return eval_part();
                    },
                    fbest);
                if (fbest > cur) {
                    mod.cat_weights = old_w;
                    mod.cat_rates = old_r;
                    mod.cat_weights[k] = std::exp(best_lw);
                    mod.normalize_freerates();
                    cur = fbest;
                } else {
                    mod.cat_weights = old_w;
                    mod.cat_rates = old_r;
                }
            }
        }
    }

    // 4. Optional proportion of invariant sites (+I)
    if (opt_pinv) {
        double old_p = mod.pinv;
        double fbest = cur;
        double best_p = brent_max(
            0.0, 0.85, old_p, 0.01, 12,
            [&](double pv) {
                mod.pinv = pv;
                return eval_part();
            },
            fbest);
        if (fbest > cur) {
            mod.pinv = best_p;
            cur = fbest;
        } else {
            mod.pinv = old_p;
        }
    }

    eng.invalidate_part(p_idx);
    return cur;
}

bool try_upgrade_rate_het(LikelihoodEngine& eng, PartitionModel& model, const SearchConfig& cfg) {
    if (!cfg.auto_rate_het || cfg.use_pinv || cfg.rate_mode != RateHetMode::Gamma4) return false;
    const auto& aln = eng.aln();
    bool any_changed = false;

    for (size_t p = 0; p < aln.partitions.size(); ++p) {
        const auto& part = aln.partitions[p];
        if (part.raw_site_count < 200 || part.pat_start >= part.pat_end) continue;
        auto& mod = model.models[p];
        if (mod.rate_mode != RateHetMode::Gamma4 || mod.n_cats != 4 || mod.pinv > 0.0) continue;

        const double n_sites = static_cast<double>(part.raw_site_count);
        const double base_lnL = optimize_submodel_params(eng, model, p, false, false, true, false);
        const SubModel base_mod = mod;

        // Exact AICc difference penalty when adding dk parameters over +G4 (base k_rate = 1)
        auto aicc_penalty = [&](double dk, double k_cand) -> double {
            double denom = std::max(1.0, n_sites - k_cand - 1.0);
            return cfg.r4_penalty_mult * (2.0 * dk * n_sites / denom);
        };

        // Candidate 1: +G4+I (only if partition has >= 8% constant sites)
        double const_sites = 0.0;
        for (size_t pat = part.pat_start; pat < part.pat_end; ++pat) {
            if (aln.pat_is_const[pat]) const_sites += static_cast<double>(aln.weights[pat]);
        }
        double best_pen_gain = 0.0;
        SubModel best_mod = base_mod;

        if (const_sites >= 0.08 * n_sites) {
            mod = base_mod;
            double gi_lnL = optimize_submodel_params(eng, model, p, false, false, true, true);
            // 1 extra parameter (pinv), total rate-het params = 2
            double pen_gain = 2.0 * (gi_lnL - base_lnL) - aicc_penalty(1.0, 2.0);
            if (pen_gain > best_pen_gain && mod.pinv > 0.02) {
                best_pen_gain = pen_gain;
                best_mod = mod;
            }
        }

        // Candidate 2: +R4 (FreeRate4), initialized directly from fitted +G4 so R4 >= G4
        mod = base_mod;
        mod.rate_mode = RateHetMode::FreeRate4;
        mod.normalize_freerates();
        double r4_lnL = base_lnL;
        for (int sw = 0; sw < 2; ++sw) {
            r4_lnL = optimize_submodel_params(eng, model, p, false, false, true, false);
        }
        // 5 extra parameters over Gamma4 (3 free weights + 3 free rates - 1 alpha), total rate-het params = 6
        double r4_pen_gain = 2.0 * (r4_lnL - base_lnL) - aicc_penalty(5.0, 6.0);
        if (r4_pen_gain > best_pen_gain) {
            best_pen_gain = r4_pen_gain;
            best_mod = mod;
        }

        mod = best_mod;
        eng.invalidate_part(p);
        if (best_pen_gain > 0.0) any_changed = true;
    }
    return any_changed;
}

double optimize_all_model_params(LikelihoodEngine& eng, PartitionModel& model, const SearchConfig& cfg,
                                 bool opt_gtr = true) {
    const auto& aln = eng.aln();
    const size_t n_parts = aln.partitions.size();

    // Optimize partition rate multipliers first (if >1 partition)
    if (n_parts > 1) {
        int u = (eng.tree().n_taxa >= 3) ? eng.tree().n_taxa : 0;
        int v = eng.tree().nbr[u][0];
        double t_uv = eng.tree().blen[u][0];
        for (size_t p = 0; p < n_parts; ++p) {
            if (aln.partitions[p].pat_start >= aln.partitions[p].pat_end) continue;
            auto& mod = model.models[p];
            double old_m = mod.rate_mult;
            double old_lnL = 0.0, d1 = 0.0, d2 = 0.0;
            eng.invalidate_all();
            eng.edge_derivatives_part(u, v, t_uv, p, old_lnL, d1, d2);
            double fbest = old_lnL;
            double best_lm = brent_max(
                std::log(0.05), std::log(20.0), std::log(old_m), 0.02, 14,
                [&](double lm) {
                    mod.rate_mult = std::exp(lm);
                    eng.invalidate_part(p);
                    double lnL = 0.0, a = 0.0, b = 0.0;
                    eng.edge_derivatives_part(u, v, t_uv, p, lnL, a, b);
                    return lnL;
                },
                fbest);
            mod.rate_mult = (fbest > old_lnL) ? std::exp(best_lm) : old_m;
            eng.invalidate_part(p);
        }
        double scale = model.normalize_rate_mults(aln);
        // Absorb global scale factor into all tree branch lengths to preserve exact likelihoods.
        UnrootedTree& tree = eng.tree();
        for (int a = 0; a < tree.n_nodes; ++a) {
            int deg = (a < tree.n_taxa) ? 1 : 3;
            for (int k = 0; k < deg; ++k) {
                tree.blen[a][k] = std::clamp(tree.blen[a][k] * scale, 1e-8, 10.0);
            }
        }
        eng.invalidate_all();
    }

    for (size_t p = 0; p < n_parts; ++p) {
        bool is_dna = (aln.seq_type == SeqType::DNA);
        bool do_gtr = is_dna && opt_gtr && aln.partitions[p].raw_site_count >= 120;
        bool do_freqs = is_dna && cfg.opt_dna_freqs && aln.partitions[p].raw_site_count >= 150;
        optimize_submodel_params(eng, model, p, do_gtr, do_freqs, true, cfg.use_pinv);
    }
    eng.invalidate_all();
    return eng.compute_lnL();
}

// Upgrade protein partition from F81 to regularized data-estimated GTR20 via exact Hobolth-Jensen EM.
bool try_fit_protein_gtr20(LikelihoodEngine& eng, PartitionModel& model, const SearchConfig& cfg) {
    const auto& aln = eng.aln();
    if (aln.seq_type != SeqType::Protein || !cfg.enable_prot_gtr) return false;
    if (aln.n_taxa < 10) return false;

    double total_bl = eng.tree().total_blen();
    if (static_cast<double>(aln.n_eff_sites) * total_bl < 2000.0) return false;

    bool any_upgraded = false;
    for (size_t p = 0; p < aln.partitions.size(); ++p) {
        if (aln.partitions[p].raw_site_count < 250) continue;
        double part_signal = static_cast<double>(aln.partitions[p].raw_site_count) * total_bl * model.models[p].rate_mult;
        if (part_signal < 2000.0) continue;

        PartitionModel trial_model = model;
        auto& tm = trial_model.models[p];
        if (!tm.is_f81) continue;

        double f81_lnL = eng.compute_lnL();
        std::vector<double> init_R(190, 1.0);
        tm.is_f81 = false;
        tm.R = init_R;
        tm.update_eigen();

        UnrootedTree trial_tree = eng.tree();
        LikelihoodEngine trial_eng(aln, trial_tree, trial_model, cfg.threads);
        double cur_lnL = trial_eng.compute_lnL();

        const double kappa = cfg.prot_gtr_kappa;
        std::vector<double> E_N, E_T;
        for (int iter = 0; iter < cfg.prot_gtr_em_iters; ++iter) {
            trial_eng.accumulate_em_counts(p, E_N, E_T);
            double old_norm = tm.norm_rate;
            int idx = 0;
            for (int i = 0; i < 20; ++i) {
                for (int j = i + 1; j < 20; ++j) {
                    double num = E_N[i * 20 + j] + E_N[j * 20 + i] + kappa;
                    double den = E_T[i] * tm.pi[j] + E_T[j] * tm.pi[i] + kappa;
                    tm.R[idx++] = std::clamp(num / std::max(1e-9, den), 0.02, 50.0);
                }
            }
            tm.update_eigen();
            // Compensate average rate scaling (only exact for single partition; branch opt handles multi)
            if (aln.partitions.size() == 1 && old_norm > 0.0) {
                double ratio = tm.norm_rate / old_norm;
                for (int a = 0; a < trial_tree.n_nodes; ++a) {
                    int deg = (a < trial_tree.n_taxa) ? 1 : 3;
                    for (int k = 0; k < deg; ++k) {
                        trial_tree.blen[a][k] = std::clamp(trial_tree.blen[a][k] * ratio, 1e-8, 10.0);
                    }
                }
            }
            trial_eng.invalidate_all();
            double next_lnL = trial_eng.optimize_all_branches(1, 1e-2);
            if (next_lnL < cur_lnL - 0.1) break;
            cur_lnL = next_lnL;
        }
        optimize_submodel_params(trial_eng, trial_model, p, false, false, true, cfg.use_pinv);
        cur_lnL = trial_eng.optimize_all_branches(2, 1e-3);

        // Conservative penalized gain check: only adopt GTR20 if it substantially improves fit
        // (avoids overfitting pure F81/Poisson alignments!).
        double gain = cur_lnL - f81_lnL;
        if (gain > 120.0) {
            model = trial_model;
            eng.tree() = trial_tree;
            eng.invalidate_all();
            any_upgraded = true;
        }
    }
    return any_upgraded;
}

void perturb_tree_nni(UnrootedTree& tree, int n_swaps, DeterministicRNG& rng) {
    if (tree.n_taxa < 4) return;
    for (int s = 0; s < n_swaps; ++s) {
        auto edges = collect_internal_edges(tree);
        if (edges.empty()) break;
        // Weight slightly toward shorter internal edges (weak splits are likeliest local-opt traps).
        std::vector<double> w(edges.size());
        double wsum = 0.0;
        for (size_t i = 0; i < edges.size(); ++i) {
            double len = tree.get_blen(edges[i].first, edges[i].second);
            w[i] = 1.0 / (0.05 + len);
            wsum += w[i];
        }
        double r = rng.next_uniform() * wsum;
        size_t pick = 0;
        double acc = 0.0;
        for (size_t i = 0; i < edges.size(); ++i) {
            acc += w[i];
            if (r <= acc) { pick = i; break; }
        }
        int u = edges[pick].first;
        int v = edges[pick].second;
        int su_v = tree.find_slot(u, v);
        int sv_u = tree.find_slot(v, u);
        if (su_v < 0 || sv_u < 0) continue;
        int su_b = (su_v + 1 + static_cast<int>(rng.next_index(2))) % 3;
        int sv_c = (sv_u + 1 + static_cast<int>(rng.next_index(2))) % 3;
        int b = tree.nbr[u][su_b];
        int sb_u = tree.slot[u][su_b];
        double tb = tree.blen[u][su_b];
        int c = tree.nbr[v][sv_c];
        int sc_v = tree.slot[v][sv_c];
        double tc = tree.blen[v][sv_c];
        tree.connect(u, su_b, c, sc_v, tc);
        tree.connect(v, sv_c, b, sb_u, tb);
    }
}

UnrootedTree select_best_starting_tree(const Alignment& aln, const PartitionModel& init_model,
                                       const SearchConfig& cfg) {
    const int n = static_cast<int>(aln.n_taxa);
    if (aln.seq_type == SeqType::Protein || n > 400) {
        auto D = compute_distance_matrix(aln, DistModel::Auto, cfg.threads);
        return UnrootedTree::build_rapidnj(D, n);
    }

    // For DNA with N <= 400, evaluate BioNJ trees built from TN93, F81, and LogDet distances;
    // pick the one with highest initial ML score!
    const DistModel models[] = {DistModel::TN93, DistModel::F81, DistModel::LogDet};
    UnrootedTree cand_trees[3];
    double cand_lnLs[3] = {-std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()};

    const int outer_t = (cfg.threads >= 3) ? 3 : 1;
    #pragma omp parallel for num_threads(outer_t) schedule(static) if(outer_t > 1)
    for (int i = 0; i < 3; ++i) {
        auto D = compute_distance_matrix(aln, models[i], outer_t > 1 ? 1 : cfg.threads);
        cand_trees[i] = UnrootedTree::build_bionj(D, n);
        LikelihoodEngine eng(aln, cand_trees[i], init_model, outer_t > 1 ? 1 : cfg.threads);
        cand_lnLs[i] = eng.optimize_all_branches(1, 1e-1);
    }

    int best_i = 0;
    for (int i = 1; i < 3; ++i) {
        if (cand_lnLs[i] > cand_lnLs[best_i]) best_i = i;
    }
    return std::move(cand_trees[best_i]);
}

}  // namespace

SearchResult infer_tree_ml(const Alignment& aln, const SearchConfig& cfg) {
    SearchResult res;
    const int n = static_cast<int>(aln.n_taxa);

    if (n <= 2) {
        res.tree.init_empty(n);
        if (n == 2) {
            auto D = compute_distance_matrix(aln, DistModel::Auto, cfg.threads);
            res.tree.connect(0, 0, 1, 0, D[1]);
        }
        res.model.init_default(aln, cfg.rate_mode, cfg.n_cats);
        return res;
    }

    if (n == 3) {
        auto D = compute_distance_matrix(aln, DistModel::Auto, cfg.threads);
        res.tree = UnrootedTree::build_bionj(D, 3);
        res.model.init_default(aln, cfg.rate_mode, cfg.n_cats);
        LikelihoodEngine eng(aln, res.tree, res.model, cfg.threads);
        res.final_lnL = eng.optimize_all_branches(4, 1e-4);
        return res;
    }

    // Memory safeguard: estimate double-precision CLV buffer size for K=4.
    int effective_cats = cfg.n_cats;
    RateHetMode effective_rmode = cfg.rate_mode;
    uint64_t est_bytes = static_cast<uint64_t>(n - 2) * static_cast<uint64_t>(aln.n_patterns) *
                         static_cast<uint64_t>(effective_cats) * static_cast<uint64_t>(aln.n_states) * 8ULL;
    constexpr uint64_t kMemBudget = 2ULL << 30;  // 2 GiB deterministic CLV cap
    if (est_bytes > kMemBudget && effective_cats > 1) {
        effective_cats = 1;
        effective_rmode = RateHetMode::None;
    }

    res.model.init_default(aln, effective_rmode, effective_cats, /*force_f81=*/(aln.seq_type == SeqType::Protein));
    res.tree = select_best_starting_tree(aln, res.model, cfg);

    // If still above memory budget even with K=1 (e.g., gigantic alignment), return BioNJ/RapidNJ safely.
    uint64_t final_bytes = static_cast<uint64_t>(n - 2) * static_cast<uint64_t>(aln.n_patterns) *
                           static_cast<uint64_t>(effective_cats) * static_cast<uint64_t>(aln.n_states) * 8ULL;
    if (final_bytes > (4ULL << 30)) {
        return res;
    }

    LikelihoodEngine eng(aln, res.tree, res.model, cfg.threads);
    double cur_lnL = eng.optimize_all_branches(2, 1e-2);

    // Initial model parameter optimization (exchangeabilities, gamma alpha, partition multipliers)
    cur_lnL = optimize_all_model_params(eng, res.model, cfg, /*opt_gtr=*/true);
    cur_lnL = eng.optimize_all_branches(2, 1e-2);

    // Phase 1: NNI convergence
    int nni_rounds = (n <= 200) ? 10 : (n <= 800 ? 6 : 4);
    cur_lnL = run_nni_search(eng, cur_lnL, nni_rounds, /*polish_local=*/(n <= 300), 1e-3);
    cur_lnL = eng.optimize_all_branches(2, 1e-2);

    // Re-optimize model parameters after initial topology improvement
    cur_lnL = optimize_all_model_params(eng, res.model, cfg, /*opt_gtr=*/true);
    cur_lnL = eng.optimize_all_branches(2, 1e-2);

    // Optional Protein regularized GTR20 upgrade
    if (aln.seq_type == SeqType::Protein && cfg.enable_prot_gtr) {
        if (try_fit_protein_gtr20(eng, res.model, cfg)) {
            res.used_prot_gtr = true;
            cur_lnL = eng.compute_lnL();
            cur_lnL = run_nni_search(eng, cur_lnL, 6, (n <= 200), 1e-3);
        }
    }

    // Principled BIC-gated rate-heterogeneity upgrade (+G4 -> +R4 or +G4+I)
    if (try_upgrade_rate_het(eng, res.model, cfg)) {
        cur_lnL = eng.optimize_all_branches(2, 1e-3);
        cur_lnL = optimize_all_model_params(eng, res.model, cfg, /*opt_gtr=*/true);
        cur_lnL = run_nni_search(eng, cur_lnL, 4, (n <= 300), 1e-3);
    }

    // Phase 2: SPR search (adaptive deterministic radius & rounds)
    if (cfg.enable_spr) {
        int spr_radius = 3;
        int spr_rounds = 1;
        int top_k = 2;
        if (n <= 90) {
            spr_radius = 25;
            spr_rounds = 4;
            top_k = 4;
        } else if (n <= 200) {
            spr_radius = 10;
            spr_rounds = 3;
            top_k = 3;
        } else if (n <= 600) {
            spr_radius = 5;
            spr_rounds = 2;
            top_k = 2;
        } else {
            spr_radius = 3;
            spr_rounds = 1;
            top_k = 2;
        }
        cur_lnL = run_spr_search(eng, cur_lnL, spr_radius, spr_rounds, top_k, 2e-3);
        cur_lnL = optimize_all_model_params(eng, res.model, cfg, /*opt_gtr=*/true);
        cur_lnL = eng.optimize_all_branches(2, 1e-3);
        cur_lnL = run_nni_search(eng, cur_lnL, 4, (n <= 300), 1e-3);
    }

    // Phase 3: Parallel deterministic Iterated Local Search (ILS) for escaping local optima on small/medium trees
    if (cfg.enable_ils && n >= 8 && n <= 200) {
        int n_ils = (n <= 90) ? 8 : (n <= 140 ? 4 : 2);
        if (res.used_prot_gtr) n_ils = std::min(n_ils, 4);

        const int outer_t = std::min(cfg.threads, n_ils);
        std::vector<UnrootedTree> trial_trees(n_ils);
        std::vector<PartitionModel> trial_models(n_ils);
        std::vector<double> trial_lnLs(n_ils, -std::numeric_limits<double>::infinity());

        #pragma omp parallel for num_threads(outer_t) schedule(dynamic, 1) if(outer_t > 1)
        for (int r = 0; r < n_ils; ++r) {
            DeterministicRNG rng(cfg.seed + static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL);
            UnrootedTree t_tree = res.tree;
            int n_swaps = std::max(3, n / 10);
            perturb_tree_nni(t_tree, n_swaps, rng);

            PartitionModel t_model = res.model;
            int inner_t = (outer_t > 1) ? 1 : cfg.threads;
            LikelihoodEngine t_eng(aln, t_tree, t_model, inner_t);
            double t_lnL = t_eng.optimize_all_branches(1, 5e-2);
            t_lnL = run_nni_search(t_eng, t_lnL, 6, true, 2e-3);
            if (cfg.enable_spr && n <= 120 && !res.used_prot_gtr) {
                t_lnL = run_spr_search(t_eng, t_lnL, 12, 2, 3, 2e-3);
            } else if (cfg.enable_spr && n <= 200) {
                t_lnL = run_spr_search(t_eng, t_lnL, 6, 1, 2, 5e-3);
            }
            t_lnL = t_eng.optimize_all_branches(2, 1e-3);
            trial_trees[r] = std::move(t_tree);
            trial_models[r] = std::move(t_model);
            trial_lnLs[r] = t_lnL;
        }

        // Deterministic reduction: keep strictly highest lnL (ties broken by lowest restart index r).
        double best_lnL = cur_lnL;
        int best_r = -1;
        for (int r = 0; r < n_ils; ++r) {
            if (trial_lnLs[r] > best_lnL + 5e-3) {
                best_lnL = trial_lnLs[r];
                best_r = r;
            }
        }
        if (best_r >= 0) {
            res.tree = std::move(trial_trees[best_r]);
            res.model = std::move(trial_models[best_r]);
        }
    }

    // Phase 4: Final model + tight branch-length polish
    {
        LikelihoodEngine final_eng(aln, res.tree, res.model, cfg.threads);
        final_eng.optimize_all_branches(2, 1e-3);
        optimize_all_model_params(final_eng, res.model, cfg, /*opt_gtr=*/true);
        res.final_lnL = final_eng.optimize_all_branches(6, 1e-4);
    }

    return res;
}

}  // namespace arborml
