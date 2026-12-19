#include "tree.hpp"
#include "io.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace arborml {

void UnrootedTree::init_empty(int n_leaves) {
    n_taxa = n_leaves;
    n_nodes = (n_leaves >= 3) ? (2 * n_leaves - 2) : n_leaves;
    nbr.assign(n_nodes, {-1, -1, -1});
    slot.assign(n_nodes, {-1, -1, -1});
    blen.assign(n_nodes, {0.0, 0.0, 0.0});
}

void UnrootedTree::connect(int u, int su, int v, int sv, double len) {
    nbr[u][su] = v;
    slot[u][su] = sv;
    blen[u][su] = len;
    nbr[v][sv] = u;
    slot[v][sv] = su;
    blen[v][sv] = len;
}

int UnrootedTree::find_slot(int u, int target) const {
    if (nbr[u][0] == target) return 0;
    if (nbr[u][1] == target) return 1;
    if (nbr[u][2] == target) return 2;
    return -1;
}

double UnrootedTree::get_blen(int u, int v) const {
    int s = find_slot(u, v);
    return (s >= 0) ? blen[u][s] : 0.0;
}

void UnrootedTree::set_blen(int u, int v, double len) {
    int su = find_slot(u, v);
    int sv = slot[u][su];
    blen[u][su] = len;
    blen[v][sv] = len;
}

double UnrootedTree::total_blen() const {
    double sum = 0.0;
    for (int u = 0; u < n_nodes; ++u) {
        int deg = (u < n_taxa) ? 1 : 3;
        for (int k = 0; k < deg; ++k) {
            if (nbr[u][k] > u) sum += blen[u][k];
        }
    }
    return sum;
}

bool UnrootedTree::validate() const {
    if (n_taxa < 3) return true;
    if (static_cast<int>(nbr.size()) != 2 * n_taxa - 2) return false;
    for (int u = 0; u < n_nodes; ++u) {
        int deg = (u < n_taxa) ? 1 : 3;
        for (int k = 0; k < deg; ++k) {
            int v = nbr[u][k];
            int sv = slot[u][k];
            if (v < 0 || v >= n_nodes || sv < 0 || sv >= 3) return false;
            if (nbr[v][sv] != u || slot[v][sv] != k) return false;
            if (!std::isfinite(blen[u][k]) || blen[u][k] < 0.0) return false;
        }
    }
    return true;
}

UnrootedTree UnrootedTree::build_bionj(const std::vector<double>& D_in, int n_taxa) {
    UnrootedTree tree;
    tree.init_empty(n_taxa);
    if (n_taxa <= 1) return tree;
    if (n_taxa == 2) {
        double d = std::max(0.0, D_in[1]);
        tree.connect(0, 0, 1, 0, d);
        return tree;
    }

    const size_t N = static_cast<size_t>(n_taxa);
    std::vector<double> d(D_in);
    std::vector<double> v(D_in);  // BioNJ variance matrix initialized to D (Poisson variance model)
    std::vector<int> active(N);
    std::iota(active.begin(), active.end(), 0);
    // Map active slot index -> tree node ID
    std::vector<int> node_of(N);
    std::iota(node_of.begin(), node_of.end(), 0);

    std::vector<double> row_sum(N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        double s = 0.0;
        for (size_t j = 0; j < N; ++j) {
            if (j != i) s += d[i * N + j];
        }
        row_sum[i] = s;
    }

    int next_internal = n_taxa;
    int r = n_taxa;
    while (r > 3) {
        const double rm2 = static_cast<double>(r - 2);
        // Find pair (ia, ib) minimizing Q(i, j) = (r-2)*d[i,j] - row_sum[i] - row_sum[j]
        double best_q = std::numeric_limits<double>::infinity();
        int best_ia = 0, best_ib = 1;
        for (int a = 0; a < r; ++a) {
            int i = active[a];
            double rsi = row_sum[i];
            const double* di = d.data() + static_cast<size_t>(i) * N;
            for (int b = a + 1; b < r; ++b) {
                int j = active[b];
                double q = rm2 * di[j] - rsi - row_sum[j];
                if (q < best_q || (q == best_q && (i < active[best_ia] || (i == active[best_ia] && j < active[best_ib])))) {
                    best_q = q;
                    best_ia = a;
                    best_ib = b;
                }
            }
        }

        int i = active[best_ia];
        int j = active[best_ib];
        double dij = d[static_cast<size_t>(i) * N + j];
        double vij = v[static_cast<size_t>(i) * N + j];

        double li = 0.5 * dij + (row_sum[i] - row_sum[j]) / (2.0 * rm2);
        double lj = dij - li;
        if (li < 0.0) { lj += 0.0; li = 0.0; }
        if (lj < 0.0) { li += 0.0; lj = 0.0; }
        li = std::max(1e-7, li);
        lj = std::max(1e-7, lj);

        // Compute BioNJ optimal variance-minimizing lambda
        double lambda = 0.5;
        if (vij > 1e-12) {
            double num = 0.0;
            for (int c = 0; c < r; ++c) {
                int k = active[c];
                if (k == i || k == j) continue;
                num += v[static_cast<size_t>(j) * N + k] - v[static_cast<size_t>(i) * N + k];
            }
            lambda = 0.5 + num / (2.0 * rm2 * vij);
            lambda = std::clamp(lambda, 0.0, 1.0);
        }

        int u = next_internal++;
        int ni = node_of[i];
        int nj = node_of[j];
        int si = (ni < n_taxa) ? 0 : 2;
        int sj = (nj < n_taxa) ? 0 : 2;
        tree.connect(u, 0, ni, si, li);
        tree.connect(u, 1, nj, sj, lj);

        // Update distances and variances in-place at index i; remove best_ib from active.
        double new_row_sum = 0.0;
        for (int c = 0; c < r; ++c) {
            int k = active[c];
            if (k == i || k == j) continue;
            double dik = d[static_cast<size_t>(i) * N + k];
            double djk = d[static_cast<size_t>(j) * N + k];
            double vik = v[static_cast<size_t>(i) * N + k];
            double vjk = v[static_cast<size_t>(j) * N + k];

            double duk = lambda * (dik - li) + (1.0 - lambda) * (djk - lj);
            double vuk = lambda * vik + (1.0 - lambda) * vjk - lambda * (1.0 - lambda) * vij;
            if (duk < 0.0) duk = 0.0;
            if (vuk < 0.0) vuk = 0.0;

            row_sum[k] += duk - dik - djk;
            d[static_cast<size_t>(i) * N + k] = duk;
            d[static_cast<size_t>(k) * N + i] = duk;
            v[static_cast<size_t>(i) * N + k] = vuk;
            v[static_cast<size_t>(k) * N + i] = vuk;
            new_row_sum += duk;
        }
        row_sum[i] = new_row_sum;
        node_of[i] = u;
        active[best_ib] = active[r - 1];
        --r;
    }

    // Final 3 active nodes form a star around the last internal node.
    int a = active[0], b = active[1], c = active[2];
    double dab = d[static_cast<size_t>(a) * N + b];
    double dac = d[static_cast<size_t>(a) * N + c];
    double dbc = d[static_cast<size_t>(b) * N + c];
    double la = std::max(1e-7, 0.5 * (dab + dac - dbc));
    double lb = std::max(1e-7, 0.5 * (dab + dbc - dac));
    double lc = std::max(1e-7, 0.5 * (dac + dbc - dab));
    int root = next_internal++;
    int na = node_of[a], nb = node_of[b], nc = node_of[c];
    tree.connect(root, 0, na, (na < n_taxa) ? 0 : 2, la);
    tree.connect(root, 1, nb, (nb < n_taxa) ? 0 : 2, lb);
    tree.connect(root, 2, nc, (nc < n_taxa) ? 0 : 2, lc);
    return tree;
}

UnrootedTree UnrootedTree::build_rapidnj(const std::vector<double>& D_in, int n_taxa) {
    // Exact branch-and-bound NJ (Simonsen et al. 2008) using sorted distance rows.
    // For smaller n (<= 1000), BioNJ has better variance modeling and takes <0.1s.
    if (n_taxa <= 1000) {
        return build_bionj(D_in, n_taxa);
    }

    UnrootedTree tree;
    tree.init_empty(n_taxa);
    const size_t N = static_cast<size_t>(n_taxa);
    const int max_clusters = 2 * n_taxa - 2;

    // Store mutable distances in a compact N x N matrix indexed by recycled slot IDs [0, N).
    std::vector<double> d(D_in);
    std::vector<double> row_sum(N, 0.0);
    std::vector<int> active(N);
    std::vector<int> pos_in_active(N);
    std::vector<int> node_of(N);
    for (size_t i = 0; i < N; ++i) {
        active[i] = static_cast<int>(i);
        pos_in_active[i] = static_cast<int>(i);
        node_of[i] = static_cast<int>(i);
        double s = 0.0;
        for (size_t j = 0; j < N; ++j)
            if (j != i) s += d[i * N + j];
        row_sum[i] = s;
    }

    // Track sorted indices per row for active clusters; tag each row with the step it was built
    // and each column with the latest step its distances were modified, so stale cross-entries are skipped
    // while every updated pair (i, k) is scanned freshly from row i!
    struct RowEntry {
        float dist;
        int col;
    };
    std::vector<std::vector<RowEntry>> sorted_rows(N);
    std::vector<int> row_step(N, 0);
    std::vector<int> col_step(N, 0);

    auto rebuild_row = [&](int i, int r, int step) {
        auto& vec = sorted_rows[i];
        vec.clear();
        vec.reserve(r);
        const double* di = d.data() + static_cast<size_t>(i) * N;
        for (int a = 0; a < r; ++a) {
            int j = active[a];
            if (j != i) vec.push_back(RowEntry{static_cast<float>(di[j]), j});
        }
        std::sort(vec.begin(), vec.end(), [](const RowEntry& x, const RowEntry& y) {
            if (x.dist != y.dist) return x.dist < y.dist;
            return x.col < y.col;
        });
        row_step[i] = step;
    };

    int r = n_taxa;
    int step = 0;
    for (int i = 0; i < n_taxa; ++i) rebuild_row(i, r, 0);
    std::vector<uint8_t> is_alive(N, 1);
    int next_internal = n_taxa;
    (void)max_clusters;

    while (r > 3) {
        const double rm2 = static_cast<double>(r - 2);
        double u_max = -std::numeric_limits<double>::infinity();
        for (int a = 0; a < r; ++a) {
            double s = row_sum[active[a]];
            if (s > u_max) u_max = s;
        }

        double best_q = std::numeric_limits<double>::infinity();
        int best_i = -1, best_j = -1;

        for (int a = 0; a < r; ++a) {
            int i = active[a];
            double rsi = row_sum[i];
            int rstep = row_step[i];
            const auto& vec = sorted_rows[i];
            for (const auto& e : vec) {
                int j = e.col;
                if (!is_alive[j] || j == i) continue;
                // Skip stale entries whose column j was updated more recently than row i;
                // those exact pairs are checked when scanning row j (which has the newer row_step).
                if (col_step[j] > rstep) continue;
                double lb = rm2 * static_cast<double>(e.dist) - rsi - u_max;
                double lb_tol = 1e-5 * (std::fabs(lb) + std::fabs(best_q) + 1.0);
                if (std::isfinite(best_q) && lb > best_q + lb_tol) break;  // Safe against float32 rounding
                double q = rm2 * d[static_cast<size_t>(i) * N + j] - rsi - row_sum[j];
                int lo = std::min(i, j), hi = std::max(i, j);
                int blo = std::min(best_i, best_j), bhi = std::max(best_i, best_j);
                if (q < best_q || (q == best_q && (best_i == -1 || lo < blo || (lo == blo && hi < bhi)))) {
                    best_q = q;
                    best_i = lo;
                    best_j = hi;
                }
            }
        }
        if (best_i < 0) {
            best_i = active[0];
            best_j = active[1];
        }

        int i = best_i;
        int j = best_j;
        double dij = d[static_cast<size_t>(i) * N + j];
        double li = std::max(1e-7, 0.5 * dij + (row_sum[i] - row_sum[j]) / (2.0 * rm2));
        double lj = std::max(1e-7, dij - (0.5 * dij + (row_sum[i] - row_sum[j]) / (2.0 * rm2)));

        int u = next_internal++;
        int ni = node_of[i];
        int nj = node_of[j];
        tree.connect(u, 0, ni, (ni < n_taxa) ? 0 : 2, li);
        tree.connect(u, 1, nj, (nj < n_taxa) ? 0 : 2, lj);

        double new_row_sum = 0.0;
        for (int c = 0; c < r; ++c) {
            int k = active[c];
            if (k == i || k == j) continue;
            double dik = d[static_cast<size_t>(i) * N + k];
            double djk = d[static_cast<size_t>(j) * N + k];
            double duk = 0.5 * (dik + djk - dij);
            if (duk < 0.0) duk = 0.0;
            row_sum[k] += duk - dik - djk;
            d[static_cast<size_t>(i) * N + k] = duk;
            d[static_cast<size_t>(k) * N + i] = duk;
            new_row_sum += duk;
        }
        row_sum[i] = new_row_sum;
        node_of[i] = u;
        is_alive[j] = 0;
        int pos_j = pos_in_active[j];
        int moved = active[r - 1];
        active[pos_j] = moved;
        pos_in_active[moved] = pos_j;
        --r;

        ++step;
        col_step[i] = step;
        rebuild_row(i, r, step);
    }

    int a = active[0], b = active[1], c = active[2];
    double dab = d[static_cast<size_t>(a) * N + b];
    double dac = d[static_cast<size_t>(a) * N + c];
    double dbc = d[static_cast<size_t>(b) * N + c];
    double la = std::max(1e-7, 0.5 * (dab + dac - dbc));
    double lb = std::max(1e-7, 0.5 * (dab + dbc - dac));
    double lc = std::max(1e-7, 0.5 * (dac + dbc - dab));
    int root = next_internal++;
    int na = node_of[a], nb = node_of[b], nc = node_of[c];
    tree.connect(root, 0, na, (na < n_taxa) ? 0 : 2, la);
    tree.connect(root, 1, nb, (nb < n_taxa) ? 0 : 2, lb);
    tree.connect(root, 2, nc, (nc < n_taxa) ? 0 : 2, lc);
    return tree;
}

std::string UnrootedTree::to_newick(const Alignment& aln, double collapse_thresh) const {
    auto format_len = [](double len) -> std::string {
        std::ostringstream oss;
        oss << std::setprecision(8) << std::max(0.0, len);
        return oss.str();
    };

    // Handle tiny raw taxon counts (1, 2, 3) cleanly, expanding exact duplicates.
    auto format_leaf_group = [&](int unique_id) -> std::string {
        const auto& grp = aln.dup_groups[unique_id];
        if (grp.size() == 1) {
            return escape_newick_name(aln.raw_names[grp[0]]);
        }
        std::string s = "(";
        for (size_t i = 0; i < grp.size(); ++i) {
            if (i > 0) s.push_back(',');
            s += escape_newick_name(aln.raw_names[grp[i]]);
            s += ":0";
        }
        s.push_back(')');
        return s;
    };

    if (n_taxa == 0) {
        return ";";
    }
    if (n_taxa == 1) {
        return format_leaf_group(0) + ";";
    }
    if (n_taxa == 2) {
        std::string dstr = format_len(blen[0][0]);
        const auto& g0 = aln.dup_groups[0];
        const auto& g1 = aln.dup_groups[1];
        if (g0.size() == 1 && g1.size() == 1) {
            return "(" + escape_newick_name(aln.raw_names[g0[0]]) + ":" + dstr + "," +
                   escape_newick_name(aln.raw_names[g1[0]]) + ":0);";
        }
        return "(" + format_leaf_group(0) + ":" + dstr + "," + format_leaf_group(1) + ":0);";
    }

    // Choose deterministic root internal node: lowest-index internal node (n_taxa).
    const int root = n_taxa;

    // Iterative DFS to build rooted children list, collapsing internal edges with length <= collapse_thresh.
    std::vector<std::vector<std::pair<int, double>>> children(n_nodes);
    std::vector<int> parent(n_nodes, -1);
    std::vector<double> pblen(n_nodes, 0.0);
    std::vector<int> order;
    order.reserve(n_nodes);

    std::vector<int> stack;
    stack.push_back(root);
    parent[root] = root;
    while (!stack.empty()) {
        int u = stack.back();
        stack.pop_back();
        order.push_back(u);
        if (u < n_taxa) continue;
        // Collect neighbors in deterministic order (sorted by node ID)
        std::array<int, 3> ord = {0, 1, 2};
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return nbr[u][a] < nbr[u][b];
        });
        for (int k : ord) {
            int v = nbr[u][k];
            if (v == parent[u]) continue;
            parent[v] = u;
            pblen[v] = blen[u][k];
            children[u].push_back({v, blen[u][k]});
            stack.push_back(v);
        }
    }

    // Post-order serialization (iterative to avoid stack overflow on huge trees).
    std::vector<std::string> sub(n_nodes);
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        int u = *it;
        if (u < n_taxa) {
            sub[u] = format_leaf_group(u);
            continue;
        }
        // Gather effective children (flattening collapsed zero-length internal children)
        std::vector<std::pair<int, double>> eff;
        for (const auto& [v, len] : children[u]) {
            if (v >= n_taxa && collapse_thresh >= 0.0 && len <= collapse_thresh) {
                // Splice grandchildren directly under u
                // Handled by storing raw string chunks below
                eff.push_back({v, len});
            } else {
                eff.push_back({v, len});
            }
        }
        // Build node string; if a child internal node is collapsed, emit its comma-separated body directly
        std::string out;
        if (u == root) out.push_back('(');
        else out.push_back('(');
        bool first = true;
        for (const auto& [v, len] : eff) {
            if (!first) out.push_back(',');
            first = false;
            if (v >= n_taxa && collapse_thresh >= 0.0 && len <= collapse_thresh) {
                // Strip outer parens from sub[v]
                out += sub[v].substr(1, sub[v].size() - 2);
            } else {
                out += sub[v];
                out.push_back(':');
                out += format_len(len);
            }
        }
        out.push_back(')');
        sub[u] = std::move(out);
    }
    sub[root].push_back(';');
    return sub[root];
}

}  // namespace arborml
