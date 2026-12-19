#pragma once

#include "types.hpp"

#include <string>
#include <vector>

namespace arborml {

RawMSA read_fasta(const std::string& path);
std::vector<LocusDef> read_adjacent_loci(const std::string& msa_path, size_t n_sites);
SeqType detect_sequence_type(const RawMSA& msa);
std::string escape_newick_name(const std::string& name);
void write_newick_file(const std::string& path, const std::string& newick);

}  // namespace arborml
