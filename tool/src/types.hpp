#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace arborml {

enum class SeqType {
    DNA = 0,
    Protein = 1
};

struct RawMSA {
    std::vector<std::string> names;
    std::vector<std::string> seqs;
    size_t n_sites = 0;
};

struct LocusDef {
    std::string name;
    size_t start_0 = 0;  // 0-based inclusive
    size_t end_0 = 0;    // 0-based inclusive
};

// Deterministic xoshiro256** PRNG seeded via SplitMix64.
class DeterministicRNG {
public:
    explicit DeterministicRNG(uint64_t seed = 0x51A7C0DE20261219ULL) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9E3779B97F4A7C15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            s_[i] = z ^ (z >> 31);
        }
    }

    uint64_t next_u64() {
        const uint64_t result = rotl(s_[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    size_t next_index(size_t bound) {
        if (bound <= 1) return 0;
        // Rejection sampling for unbiased bounded integer
        uint64_t threshold = (0ULL - static_cast<uint64_t>(bound)) % static_cast<uint64_t>(bound);
        for (;;) {
            uint64_t r = next_u64();
            if (r >= threshold) return static_cast<size_t>(r % static_cast<uint64_t>(bound));
        }
    }

    double next_uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

private:
    static uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }
    uint64_t s_[4]{};
};

}  // namespace arborml
