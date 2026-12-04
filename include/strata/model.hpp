// include/strata/model.hpp - which model of the qwen4exp family this engine is compiled for.
//
// The kernels are specialised to one model's sizes (the fused hyper-connection read, the prompt path, the PLE
// post-ops and the n-gram hash have them as compile-time constants), so the model is chosen when the engine is
// built:
//
//   (default)                         Qwen3.8-Flash-Next   2560 wide, 48 layers, 512 experts (10 per token)
//   -DSTRATA_MODEL=qwen4-35b-a3b      Qwen4-35B-A3B        2048 wide, 40 layers, 256 experts (8 per token)
//
// Both are the same architecture (GDN / QSA mixers, gated residual, n-gram embedding at layer 1, MoE, one MTP
// layer); only the sizes below differ.  Every size a kernel depends on is named here once, and the engine refuses
// a model file whose metadata says otherwise (check_architecture, the layout checks at load).
#pragma once

#include <cstdint>

namespace strata::model {

#if defined(STRATA_MODEL_QWEN4_35B_A3B)

inline constexpr const char* kName = "qwen4-35b-a3b";
inline constexpr int kEmbd = 2048;          // qwen4exp.embedding_length
inline constexpr int kLayers = 40;          // qwen4exp.block_count without the MTP block
inline constexpr int kHeads = 16;           // qwen4exp.attention.head_count (QSA query heads)
inline constexpr int kSsmVHeads = 32;       // qwen4exp.ssm.time_step_rank (GDN value heads)
inline constexpr int kHcLowRank = 256;      // qwen4exp.hyper_connection.low_rank
inline constexpr int kExperts = 256;        // qwen4exp.expert_count
inline constexpr int kExpertsUsed = 8;      // qwen4exp.expert_used_count
inline constexpr int kExpertFf = 512;       // qwen4exp.expert_feed_forward_length (and the shared expert's)
inline constexpr int kPleHeadDim = 128;     // qwen4exp.embedding_length_per_layer_input
inline constexpr uint64_t kPleTableRows = 160003584ull;   // per_layer_token_embd.weight's ne1
// qwen4exp.ple.head_vocab_sizes / head_offsets (the offsets are the running sum of the sizes)
inline constexpr uint64_t kPleHeadVocab[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                                               10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                                               10000261, 10000271, 10000303, 10000339};
inline constexpr uint64_t kPleHeadOffset[16] = {0,         10000019,  20000098,  30000201, 40000322,  50000461,
                                                60000602,  70000771,  80000960,  90001183, 100001412, 110001659,
                                                120001912, 130002173, 140002444, 150002747};

#else   // Qwen3.8-Flash-Next

inline constexpr const char* kName = "qwen3.8-flash-next";
inline constexpr int kEmbd = 2560;
inline constexpr int kLayers = 48;
inline constexpr int kHeads = 24;
inline constexpr int kSsmVHeads = 48;
inline constexpr int kHcLowRank = 320;
inline constexpr int kExperts = 512;
inline constexpr int kExpertsUsed = 10;
inline constexpr int kExpertFf = 640;
inline constexpr int kPleHeadDim = 160;
inline constexpr uint64_t kPleTableRows = 320001536ull;
#define STRATA_MODEL_FLASH_NEXT 1

#endif

// the same in both models
inline constexpr int kHc = 4;               // qwen4exp.hyper_connection.count
inline constexpr int kHcDim = kHc * kEmbd;
inline constexpr int kHeadsKv = 2;
inline constexpr int kHeadDim = 256;
inline constexpr int kQsaInterval = 4;      // every 4th layer is full attention
inline constexpr int kQsaLayers = kLayers / kQsaInterval;
inline constexpr int kSsmState = 128;       // qwen4exp.ssm.state_size
inline constexpr int kSsmKHeads = 16;       // qwen4exp.ssm.group_count
inline constexpr int kSsmValueDim = kSsmState * kSsmVHeads;                       // 6144 / 4096
inline constexpr int kSsmConvChannels = 2 * kSsmState * kSsmKHeads + kSsmValueDim; // 10240 / 8192
inline constexpr int kAttnDim = kHeads * kHeadDim;                                 // 6144 / 4096
inline constexpr int kVocab = 248320;

static_assert(kEmbd % 256 == 0, "K-quant rows and the Q8_K activation need n_embd in whole 256-blocks");
static_assert(kPleHeadDim * 16 == kEmbd, "the 16 n-gram heads flatten to exactly n_embd");

}  // namespace strata::model
