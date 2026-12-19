#include "io.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace arborml {

namespace {

std::string trim_cr(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
    return s;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string directory_of(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return path.substr(0, pos);
}

bool file_exists(const std::string& path) {
    std::ifstream in(path);
    return in.good();
}

}  // namespace

RawMSA read_fasta(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open input FASTA: " + path);
    }

    RawMSA msa;
    std::unordered_set<std::string> seen;
    std::string line;
    std::string cur_name;
    std::string cur_seq;
    bool in_record = false;

    auto flush = [&]() {
        if (!in_record) return;
        if (cur_name.empty()) {
            throw std::runtime_error("Empty taxon name in FASTA");
        }
        if (!seen.insert(cur_name).second) {
            throw std::runtime_error("Duplicate taxon name in FASTA: " + cur_name);
        }
        if (cur_seq.empty()) {
            throw std::runtime_error("Empty sequence for taxon: " + cur_name);
        }
        if (msa.seqs.empty()) {
            msa.n_sites = cur_seq.size();
        } else if (cur_seq.size() != msa.n_sites) {
            throw std::runtime_error("Unaligned sequence length for taxon: " + cur_name);
        }
        msa.names.push_back(std::move(cur_name));
        msa.seqs.push_back(std::move(cur_seq));
        cur_name.clear();
        cur_seq.clear();
        in_record = false;
    };

    while (std::getline(in, line)) {
        line = trim_cr(std::move(line));
        if (line.empty()) continue;
        if (line[0] == '>') {
            flush();
            std::string header = trim_ws(line.substr(1));
            // Standard FASTA ID is the first whitespace-delimited token; preserve exact case.
            size_t ws = 0;
            while (ws < header.size() && !std::isspace(static_cast<unsigned char>(header[ws]))) ++ws;
            cur_name = header.substr(0, ws);
            in_record = true;
        } else {
            if (!in_record) {
                throw std::runtime_error("FASTA sequence data appeared before header");
            }
            for (char c : line) {
                if (!std::isspace(static_cast<unsigned char>(c))) {
                    cur_seq.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
                }
            }
        }
    }
    flush();

    if (msa.names.empty()) {
        throw std::runtime_error("Input FASTA contains no sequences");
    }
    return msa;
}

std::vector<LocusDef> read_adjacent_loci(const std::string& msa_path, size_t n_sites) {
    std::string loci_path = directory_of(msa_path) + "/loci.tsv";
    if (!file_exists(loci_path)) {
        return {};
    }
    std::ifstream in(loci_path);
    if (!in) return {};

    std::string line;
    if (!std::getline(in, line)) return {};
    line = trim_cr(std::move(line));
    if (line.empty()) return {};

    std::vector<std::string> hdr;
    {
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, '\t')) hdr.push_back(trim_ws(tok));
    }
    if (hdr.size() < 3 || hdr[0] != "locus" || hdr[1] != "start" || hdr[2] != "end") {
        throw std::runtime_error("Invalid loci.tsv header; expected locus<TAB>start<TAB>end");
    }

    std::vector<LocusDef> loci;
    while (std::getline(in, line)) {
        line = trim_cr(std::move(line));
        if (trim_ws(line).empty()) continue;
        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, '\t')) cols.push_back(trim_ws(tok));
        if (cols.size() < 3) {
            throw std::runtime_error("Invalid row in loci.tsv: " + line);
        }
        long long st = std::stoll(cols[1]);
        long long en = std::stoll(cols[2]);
        if (st < 1 || en < st || static_cast<size_t>(en) > n_sites) {
            throw std::runtime_error("Out-of-range coordinates in loci.tsv: " + line);
        }
        loci.push_back(LocusDef{cols[0], static_cast<size_t>(st - 1), static_cast<size_t>(en - 1)});
    }
    std::sort(loci.begin(), loci.end(), [](const LocusDef& a, const LocusDef& b) {
        if (a.start_0 != b.start_0) return a.start_0 < b.start_0;
        if (a.end_0 != b.end_0) return a.end_0 < b.end_0;
        return a.name < b.name;
    });
    return loci;
}

SeqType detect_sequence_type(const RawMSA& msa) {
    uint64_t dna_exact = 0;
    uint64_t dna_ambig = 0;
    uint64_t protein_only = 0;
    uint64_t total_alpha = 0;

    // Sample deterministically across all sequences (full scan is fast; cap at 20M chars if enormous)
    const size_t n_taxa = msa.seqs.size();
    const size_t n_sites = msa.n_sites;
    const size_t total_cells = n_taxa * n_sites;
    const size_t stride = total_cells > 20000000ULL ? (total_cells / 20000000ULL) : 1;

    size_t idx = 0;
    for (size_t i = 0; i < n_taxa; ++i) {
        const std::string& s = msa.seqs[i];
        for (size_t j = 0; j < n_sites; ++j, ++idx) {
            if (stride > 1 && (idx % stride) != 0) continue;
            char c = s[j];
            if (c == '-' || c == '?' || c == '.' || c == '*') continue;
            if (c == 'A' || c == 'C' || c == 'G' || c == 'T' || c == 'U') {
                ++dna_exact;
                ++total_alpha;
            } else if (c == 'R' || c == 'Y' || c == 'S' || c == 'W' || c == 'K' || c == 'M' ||
                       c == 'B' || c == 'D' || c == 'H' || c == 'V' || c == 'N') {
                // Note: R,Y,S,W,K,M,D,H,V,N are also valid AA letters; check protein-only ones too.
                ++dna_ambig;
                ++total_alpha;
            } else if (c == 'E' || c == 'F' || c == 'I' || c == 'L' || c == 'P' || c == 'Q' ||
                       c == 'Z' || c == 'J' || c == 'O') {
                ++protein_only;
                ++total_alpha;
            } else if (c == 'X') {
                // Unknown AA or ambiguous symbol
                ++protein_only;
                ++total_alpha;
            } else {
                ++total_alpha;
            }
        }
    }
    if (total_alpha == 0) return SeqType::DNA;
    // Protein alignments typically have many E/F/I/L/P/Q/X chars (>5% easily) and far lower ACGTU share.
    if (protein_only > 0 && static_cast<double>(dna_exact) / static_cast<double>(total_alpha) < 0.85) {
        return SeqType::Protein;
    }
    if (static_cast<double>(dna_exact + dna_ambig) / static_cast<double>(total_alpha) >= 0.90 &&
        static_cast<double>(protein_only) / static_cast<double>(total_alpha) < 0.01) {
        return SeqType::DNA;
    }
    return SeqType::Protein;
}

std::string escape_newick_name(const std::string& name) {
    bool needs_quote = false;
    for (char c : name) {
        if (std::isspace(static_cast<unsigned char>(c)) || c == '(' || c == ')' || c == ',' ||
            c == ':' || c == ';' || c == '[' || c == ']' || c == '\'') {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) return name;
    std::string out;
    out.reserve(name.size() + 4);
    out.push_back('\'');
    for (char c : name) {
        if (c == '\'') out.push_back('\'');
        out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

void write_newick_file(const std::string& path, const std::string& newick) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open output Newick file: " + path);
    }
    out << newick;
    if (newick.empty() || newick.back() != '\n') out << '\n';
    if (!out) {
        throw std::runtime_error("Failed while writing output Newick file: " + path);
    }
}

}  // namespace arborml
