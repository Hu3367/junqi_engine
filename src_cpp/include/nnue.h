#pragma once
// C++ 嵌入式超轻量纯公共态稀疏定点 NNUE 叶节点评估器（切片 4 / Tier 3）。
//
// 核心约束与特性：
//   1. 100% 纯公共信息：严禁读取未翻暗子（!st.revealed[pos]）的 color 或 rank；
//   2. 严格零和反对称：双视角累加器 (us, them) 经对称隐藏层与差分读出，保证
//      eval_nnue_expert_state(st, 0) == -eval_nnue_expert_state(st, 1) 逐位恒成立；
//   3. 100% 整数定点算术（INT16 权重/激活 + INT32 累加 + SSE2 _mm_madd_epi16 加速）：
//      无浮点顺序误差，Python 与 C++ 双端返回值逐位零误差一致；
//   4. 体积 < 430 KB（常驻单核 L2 Cache），单次评估耗时 ~120–180 ns。
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "eval_expert.h"

namespace junqi {

constexpr int NNUE_INPUT_DIM = 1648;
constexpr int NNUE_H1 = 128;
constexpr int NNUE_H2 = 32;
constexpr int NNUE_QA = 256;
constexpr int NNUE_QB_SHIFT = 6;   // QB = 64 = 2^6
constexpr int NNUE_QO_SHIFT = 6;   // QO = 64 = 2^6
constexpr double NNUE_OUT_SCALE = 1.0 / 16384.0;  // 1 / (QA * QO) = 2^-14（IEEE754 精确幂）
constexpr double NNUE_CLIP_ABS = 80.0;

struct alignas(32) NNUEWeights {
    alignas(32) int16_t w1[NNUE_INPUT_DIM * NNUE_H1]{};
    alignas(32) int16_t b1[NNUE_H1]{};
    alignas(32) int16_t w2[NNUE_H2 * (NNUE_H1 * 2)]{};
    alignas(32) int16_t w2_plus[NNUE_H2 * NNUE_H1]{};
    alignas(32) int16_t w2_minus[NNUE_H2 * NNUE_H1]{};
    alignas(32) int32_t b2[NNUE_H2]{};
    alignas(32) int16_t w_out[NNUE_H2]{};
    bool hadamard_ready{false};
    bool loaded{false};
};

// 提取单侧纯公共态活跃稀疏特征下标（返回有效特征数，最多 <= 96 个）
int extract_nnue_perspective_features(const ExpertState& st, int us_color, bool is_us_turn,
                                      int* out_indices);

// 线程安全全局 NNUE 权重管理
bool load_global_nnue(const std::string& path);
void clear_global_nnue();
bool has_global_nnue();

// 在已构造的 ExpertState 上执行定点 NNUE 残差评估（seat 视角，分制对齐方案 B 百元分制）
// 默认启用线程局部 Finny Table 增量累加器更新，与全量重算逐位 0 误差等价。
double eval_nnue_expert_state(const ExpertState& st, int seat);
double eval_nnue_expert_state_full_refresh(const ExpertState& st, int seat);

// 供 Python 测试与桥接使用的 blob 调试/基准接口
double eval_nnue_blob(const std::string& blob, int seat);
double eval_nnue_blob_full_refresh(const std::string& blob, int seat);
std::pair<std::vector<int>, std::vector<int>> extract_nnue_features_blob(
    const std::string& blob, int seat);
double bench_nnue_ns(const std::string& blob, int iterations);
double bench_nnue_incremental_ns(const std::string& blob, int iterations);

}  // namespace junqi
