#pragma once
// 切片 3：完整专家搜索子树（_negamax + Star1 机会节点 + 走法排序）的 C++ 实现。
//
// 对应 Python 真源：junqi/search.py 的 _negamax / _evaluate_chance_flip / _order_actions
//
// **混合边界**（重要）：C++ 只拥有 `_negamax` 与机会节点这棵子树；
// 迭代加深的**根循环留在 Python**。理由：根循环承载了 `degraded`、
// `avoid`、`exact_root_scores`、`root_scores`、`_is_tactical` 等最易错的语义，
// 留在 Python 可以零风险复用既有实现与既有测试。
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

#include "expert_qsearch.h"

namespace junqi {

struct RootCandSpec {
    Action act{};
    std::string child_blob{};  // MOVE 时非空；FLIP 时为空
    double adj_offset{0.0};    // prior + after_val + urgency - r_pen
    double r_pen{0.0};
    bool is_terminal_move{false};
    double terminal_val{0.0};
    bool has_prev_val{false};
    double prev_val{0.0};
};

struct RootCandResult {
    double val{0.0};
    bool exact{false};
    bool completed{false};
};

constexpr int TT_FLAG_EXACT = 0;
constexpr int TT_FLAG_LOWER_BOUND = 1;
constexpr int TT_FLAG_UPPER_BOUND = 2;

constexpr int MAX_KILLERS = 2;
constexpr int MAX_HISTORY = 100'000;
constexpr int MAX_SEARCH_DEPTH = 64;

// 受限 Star1 展开的「战术重要性」分档（下标 = RANK_VALS 规范序 SI..QI，即
// 0=SI,1=JUN,2=SHI,3=LV,4=TUAN,5=YING,6=LIAN,7=PAI,8=GONG,9=ZHA,10=LEI,11=QI）。
//
// 受限展开原先取"剩余数量降序前 3"，而数量最多的身份恒为 连长/排长/工兵/地雷，
// 司令/军长/炸弹（1~2 枚）几乎总落入长尾只做静态估值 —— 与该增强要解决的
// "翻出敌大子被吃"盲区恰好相反（2026-09-16 实测）。
//
// ⚠ 必须与 junqi/search.py::_STAR1_IMPORTANCE 完全一致，
//   有 `expert_star1_importance()` 自检入口 + 测试守卫。
constexpr int STAR1_IMPORTANCE[12] = {5, 4, 3, 2, 2, 2, 1, 1, 1, 6, 1, 3};

// 走法排序上下文（对应 _score_action 的 tt_move / killers / history 参数）
struct OrderCtx {
    bool has_tt_move{false};
    Action tt_move{};
    int ply_depth{0};
    const std::array<std::array<Action, MAX_KILLERS>, MAX_SEARCH_DEPTH>* killers{nullptr};
    const std::array<int, MAX_SEARCH_DEPTH>* killer_n{nullptr};
    const std::array<int, NUM_CELLS * NUM_CELLS>* history{nullptr};
};

class ExpertSearch : public ExpertQSearch {
public:
    bool stopped{false};
    bool use_lmr{false};
    bool perpetual_chase_loss{true};

    bool is_stopped() const {
        return stopped || atomic_stop_.load(std::memory_order_relaxed);
    }
    void set_stopped(bool v) {
        stopped = v;
        atomic_stop_.store(v, std::memory_order_relaxed);
        if (v && shared_stop_ != nullptr) {
            shared_stop_->store(true, std::memory_order_relaxed);
        }
    }

    void reset_stats() { stats = ExpertQSearchStats{}; null_cache_valid_ = false; }
    void clear_heuristics();
    void clear_tt();

    // 相对当前时刻设置时限（毫秒）。<=0 表示不限时。
    void set_deadline_ms(double ms);
    bool deadline_active() const { return has_deadline_; }

    // 根路径哈希守卫：将根局面 Zobrist 压入子树起始 path，消除 2~4 层原路折返盲区。
    void set_root_blob(const std::string& blob);
    void clear_root_path();

    // 顶层入口：从 blob 构建局面后跑 negamax / 机会节点。
    // 每次顶层调用将路径重复栈重置为 base_path_。
    double negamax_blob(const std::string& blob, int depth, int ply_depth,
                        double alpha, double beta);
    double chance_flip_blob(const std::string& blob, int pos, int depth, int ply_depth,
                            double alpha, double beta);

    // P4 批量/多核根层并行搜索（YBWC + 战术走廊零窗口剪枝，全程释放 GIL）：
    // 先在主搜索核跑完 #0 主变候选建立紧界，再将 #1..N-1 候选分发至 num_threads 个独立搜索核并行评估。
    std::vector<RootCandResult> search_root_parallel(
        const std::string& root_blob,
        const std::vector<RootCandSpec>& cands,
        int depth,
        double win_margin,
        bool exact_all,
        double corridor_margin,
        int num_threads);

private:
    struct TTEntry {
        uint64_t key{0};
        int depth{0};
        double score{0.0};
        int flag{TT_FLAG_EXACT};
        bool used{false};
        bool has_move{false};
        Action move{};
    };

    // Hyatt 64-bit XOR 无锁共享置换表槽位（多核根层并行搜索共享，防并发读写数据撕裂）
    struct SharedTTSlot {
        std::atomic<uint64_t> xor_key{0ULL};
        std::atomic<uint64_t> data{0ULL};

        SharedTTSlot() noexcept = default;
        SharedTTSlot(const SharedTTSlot& o) noexcept
            : xor_key(o.xor_key.load(std::memory_order_relaxed)),
              data(o.data.load(std::memory_order_relaxed)) {}
        SharedTTSlot& operator=(const SharedTTSlot& o) noexcept {
            xor_key.store(o.xor_key.load(std::memory_order_relaxed), std::memory_order_relaxed);
            data.store(o.data.load(std::memory_order_relaxed), std::memory_order_relaxed);
            return *this;
        }
    };

    struct SharedTTTable {
        std::vector<SharedTTSlot> slots{};
        size_t mask{0};

        void ensure_init(size_t pow2_size = (1u << 20)) {
            if (slots.empty()) {
                slots.resize(pow2_size);
                mask = pow2_size - 1;
            }
        }
        void clear() {
            for (auto& s : slots) {
                s.xor_key.store(0ULL, std::memory_order_relaxed);
                s.data.store(0ULL, std::memory_order_relaxed);
            }
        }
    };

    std::vector<TTEntry> tt_{};
    size_t tt_mask_{0};
    SharedTTTable shared_tt_{};
    SharedTTTable* active_shared_tt_{nullptr};
    bool has_deadline_{false};
    // 以 steady_clock epoch 起的秒数保存（double），避免浮点→整数 duration 的
    // 隐式转换问题（MSVC 下 time_point + duration<double,milli> 不收敛）
    std::chrono::duration<double> deadline_{0};

    std::array<std::array<Action, MAX_KILLERS>, MAX_SEARCH_DEPTH> killers_{};
    std::array<int, MAX_SEARCH_DEPTH> killer_n_{};
    std::array<int, NUM_CELLS * NUM_CELLS> history_{};
    std::array<Action, NUM_CELLS * NUM_CELLS> countermoves_{};
    std::array<bool, NUM_CELLS * NUM_CELLS> has_cm_{};
    std::array<Action, MAX_SEARCH_DEPTH> prev_move_stack_{};
    std::array<bool, MAX_SEARCH_DEPTH> has_prev_stack_{};

    struct PathStep {
        uint64_t key{0};
        int seat{0};
        bool is_chase{false};
    };

    std::vector<uint64_t> base_path_{}; // 根循环注入的初始局面哈希集合
    std::vector<PathStep> path_{};      // 树内重复局面与单向捉子轨迹（LIFO）
    JunqiBoard root_board_snap_{};
    bool has_root_snap_{false};
    bool in_null_move_{false};

    // 同节点相邻翻棋共享 null_b 基线缓存（纯缓存，零数值偏差）
    bool null_cache_valid_{false};
    uint64_t null_cache_key_{0};
    int null_cache_ply_{-1};
    int null_cache_quiet_{-1};
    int null_cache_fqd_{-1};
    bool null_cache_need_q_{false};
    double null_cache_ambient_{0.0};
    double null_cache_quiet_d_{0.0};

    std::atomic<bool> atomic_stop_{false};
    std::atomic<bool>* shared_stop_{nullptr};
    std::vector<std::unique_ptr<ExpertSearch>> helpers_{};

    double eval_single_root_cand_(JunqiBoard& root_b, const RootCandSpec& spec, size_t cand_idx, int depth,
                                  bool use_window, double alpha_needed, bool* out_exact);

    double negamax_(JunqiBoard& b, int depth, int ply_depth, double alpha, double beta);
    double chance_flip_(JunqiBoard& b, uint8_t pos, int depth, int ply_depth,
                        double alpha, double beta);

    std::vector<Action> order_actions(const JunqiBoard& b, std::vector<Action>& acts,
                                      const OrderCtx& ctx);
    double score_action_ctx(const JunqiBoard& b, const Action& act, const OrderCtx& ctx) const;

    bool check_path_repetition(uint64_t key, int cur_turn, int cur_ply, double* out_score) const;
    void tt_store(uint64_t key, int depth, double score, int flag, const Action& mv);
    bool tt_lookup(uint64_t key, int depth, double alpha, double beta,
                   bool* has_move, Action* mv, double* out_cut) ;

    void update_cutoff_heuristics(const Action& a, int ply_depth, int depth);

    double _killer_history_bonus(const Action& act) const override;
};

}  // namespace junqi
