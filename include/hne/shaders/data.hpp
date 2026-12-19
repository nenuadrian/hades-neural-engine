#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace hne::shaders {

// xoshiro256** seeded through splitmix64, with its own normal and uniform draws, which gives the same numbers on all
// platforms and standard libraries for a seed (std::normal_distribution differs between them).
class Rng {
public:
    explicit Rng(uint64_t seed = 0);
    uint64_t next();
    double uniform();             // [0, 1)
    double normal();              // standard normal, by Box-Muller
    uint64_t below(uint64_t n);   // [0, n)

private:
    uint64_t s_[4];
    bool has_spare_ = false;
    double spare_ = 0.0;
};

// An llm.c token file: a header of 256 int32 (magic 20240520, version 1 and the token count), then uint16 tokens.
class TokenFile {
public:
    explicit TokenFile(const std::string& path);
    [[nodiscard]] size_t size() const { return tokens_.size(); }
    [[nodiscard]] const std::vector<uint16_t>& tokens() const { return tokens_; }
    // B windows of T + 1 tokens at uniform random starts, as inputs x and next-token targets y.
    void sample(Rng& rng, uint32_t B, uint32_t T, std::vector<int32_t>& x, std::vector<int32_t>& y) const;
    // B consecutive windows from token `start`, the validation batches.
    void window(size_t start, uint32_t B, uint32_t T, std::vector<int32_t>& x, std::vector<int32_t>& y) const;

private:
    std::vector<uint16_t> tokens_;
};

// The GPT-2 token table in llm.c's gpt2_tokenizer.bin format (a header of 256 int32 with magic 20240328, version 2,
// the vocabulary size and the end-of-text token, then a length byte and the bytes of each token), which
// prepare_tinystories.py writes from tiktoken.
class Tokenizer {
public:
    explicit Tokenizer(const std::string& path);
    [[nodiscard]] std::string decode(int32_t token) const;
    [[nodiscard]] std::string decode(std::span<const int32_t> tokens) const;
    // The longest token of the table at each position in turn. This matches the GPT-2 BPE on common English words
    // (and so suits prompts), while text in general can come out as other, longer token sequences than BPE gives.
    [[nodiscard]] std::vector<int32_t> encode_greedy(const std::string& text) const;
    [[nodiscard]] int32_t eot() const { return eot_; }
    [[nodiscard]] size_t size() const { return table_.size(); }

private:
    std::vector<std::string> table_;
    int32_t eot_ = 50256;
    size_t longest_ = 0;
};

// A token drawn from the first `vocab` probabilities, restricted to the top_k largest and sharpened by temperature.
int32_t sample_token(std::span<const float> probs, uint32_t vocab, Rng& rng, float temperature = 0.8f,
                     uint32_t top_k = 40);

}  // namespace hne::shaders
