#include "endgame_tb.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

#include "eval_expert.h"
#include "expert_qsearch.h"
#include "rules.h"

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace junqi {

namespace {

constexpr int MAX_DTM = 120;
constexpr uint64_t HQ_MASK = (1ULL << 1) | (1ULL << 3) | (1ULL << 56) | (1ULL << 58);

enum PieceKind : uint8_t {
    KIND_NORMAL = 0,
    KIND_GONG   = 1,
    KIND_ZHA    = 2,
};

// cfg_bits 位定义
constexpr uint8_t CFG_HQ_LOCKS       = 1 << 0;
constexpr uint8_t CFG_ENG_TURNS      = 1 << 1;
constexpr uint8_t CFG_FLAG_GONG_ONLY = 1 << 2;
constexpr uint8_t CFG_FLAG_CLEAR_LEI = 1 << 3;

inline int popcount64(uint64_t x) {
#ifdef _MSC_VER
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

inline int ctz64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

struct RailBitTables {
    uint64_t all_rail{0ULL};
    std::array<uint64_t, NUM_CELLS> step_neighbors{};

    RailBitTables() {
        step_neighbors.fill(0ULL);
        static const int drs[4] = {-1, 1, 0, 0};
        static const int dcs[4] = {0, 0, 1, -1};
        for (int sq = 0; sq < NUM_CELLS; ++sq) {
            if (!is_rail_idx(static_cast<uint8_t>(sq))) continue;
            all_rail |= (1ULL << sq);
            int r = sq / COLS, c = sq % COLS;
            uint64_t m = 0ULL;
            for (int d = 0; d < 4; ++d) {
                int nr = r + drs[d], nc = c + dcs[d];
                if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS) continue;
                int nxt = nr * COLS + nc;
                if (!is_rail_idx(static_cast<uint8_t>(nxt))) continue;
                if (is_cross_blocked(static_cast<uint8_t>(sq), static_cast<uint8_t>(nxt))) continue;
                m |= (1ULL << nxt);
            }
            step_neighbors[sq] = m;
        }
    }
};

inline const RailBitTables& rail_bits() {
    static const RailBitTables kTabs;
    return kTabs;
}

inline uint8_t classify_kind(Rank r) {
    if (r == Rank::GONG) return KIND_GONG;
    if (r == Rank::ZHA) return KIND_ZHA;
    return KIND_NORMAL;
}

// 0: A < B, 1: BOTH_DIE (同级或任一方为炸弹), 2: A > B
inline uint8_t battle_rel(Rank a, Rank b) {
    if (a == Rank::ZHA || b == Rank::ZHA || a == b) return 1;
    return (static_cast<int>(a) > static_cast<int>(b)) ? 2 : 0;
}

inline bool can_take_enemy_flag(uint8_t mover_kind, uint8_t cfg_bits, uint8_t opp_dead_mines_now) {
    if ((cfg_bits & CFG_FLAG_GONG_ONLY) != 0 && mover_kind != KIND_GONG) return false;
    if ((cfg_bits & CFG_FLAG_CLEAR_LEI) != 0 && opp_dead_mines_now < 3) return false;
    return true;
}

// 生成单枚机动子从 src 出发能一步触达的所有【空落点】与【首碰占据格】60 位掩码。
inline void gen_reach_masks(int src,
                            uint8_t kind,
                            uint8_t cfg_bits,
                            uint64_t all_occupied,
                            uint64_t* out_empty,
                            uint64_t* out_touched_occ) {
    if ((cfg_bits & CFG_HQ_LOCKS) != 0 && is_hq_idx(static_cast<uint8_t>(src))) {
        *out_empty = 0ULL;
        *out_touched_occ = 0ULL;
        return;
    }
    uint64_t emp = 0ULL;
    uint64_t occ = 0ULL;

    const CellNeighbors& nb = get_road_neighbors()[src];
    for (int i = 0; i < nb.count; ++i) {
        int np = nb.neighbors[i];
        uint64_t bit = (1ULL << np);
        if ((all_occupied & bit) != 0ULL) {
            occ |= bit;
        } else {
            emp |= bit;
        }
    }

    if (is_rail_idx(static_cast<uint8_t>(src))) {
        if (kind == KIND_GONG && (cfg_bits & CFG_ENG_TURNS) != 0) {
            const auto& rb = rail_bits();
            const uint64_t free_rail = rb.all_rail & ~all_occupied;
            uint64_t reach_r = 0ULL;
            uint64_t touch_r = rb.step_neighbors[src] & all_occupied;
            uint64_t frontier = rb.step_neighbors[src] & free_rail;
            while (frontier != 0ULL) {
                reach_r |= frontier;
                uint64_t nxt_f = 0ULL;
                uint64_t cur = frontier;
                while (cur != 0ULL) {
                    int q = ctz64(cur);
                    cur &= (cur - 1ULL);
                    nxt_f |= rb.step_neighbors[q];
                }
                touch_r |= (nxt_f & all_occupied);
                frontier = (nxt_f & free_rail) & ~reach_r;
            }
            emp |= reach_r;
            occ |= (touch_r & ~(1ULL << src));
        } else {
            static const int drs[4] = {-1, 1, 0, 0};
            static const int dcs[4] = {0, 0, 1, -1};
            int r0 = src / COLS, c0 = src % COLS;
            for (int d = 0; d < 4; ++d) {
                int cr = r0, cc = c0;
                while (true) {
                    int nr = cr + drs[d], nc = cc + dcs[d];
                    if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS) break;
                    int cur = cr * COLS + cc;
                    int nxt = nr * COLS + nc;
                    if (!is_rail_idx(static_cast<uint8_t>(nxt)) ||
                        is_cross_blocked(static_cast<uint8_t>(cur), static_cast<uint8_t>(nxt))) {
                        break;
                    }
                    uint64_t bit = (1ULL << nxt);
                    if ((all_occupied & bit) != 0ULL) {
                        occ |= bit;
                        break;
                    }
                    emp |= bit;
                    cr = nr;
                    cc = nc;
                }
            }
        }
    }

    *out_empty = emp;
    *out_touched_occ = occ;
}

// 过滤首碰占据格中的合法攻击落点（敌机动子、工兵/炸弹击敌雷、合法拔旗；自动排除行营保护）
inline uint64_t filter_legal_captures(uint64_t touched_occ,
                                      uint8_t mover_kind,
                                      bool can_cap_flag,
                                      int opp_flag_sq,
                                      uint64_t opp_mines,
                                      int e1_pos,
                                      bool can_atk_e1,
                                      int e2_pos = -1,
                                      bool can_atk_e2 = false) {
    uint64_t caps = 0ULL;
    if (can_cap_flag && opp_flag_sq >= 0 && ((touched_occ >> opp_flag_sq) & 1ULL) != 0ULL) {
        if (!is_camp_idx(static_cast<uint8_t>(opp_flag_sq))) {
            caps |= (1ULL << opp_flag_sq);
        }
    }
    if (mover_kind == KIND_GONG || mover_kind == KIND_ZHA) {
        uint64_t hit_mines = touched_occ & opp_mines;
        while (hit_mines != 0ULL) {
            int msq = ctz64(hit_mines);
            hit_mines &= (hit_mines - 1ULL);
            if (!is_camp_idx(static_cast<uint8_t>(msq))) {
                caps |= (1ULL << msq);
            }
        }
    }
    if (e1_pos >= 0 && can_atk_e1 && ((touched_occ >> e1_pos) & 1ULL) != 0ULL) {
        if (!is_camp_idx(static_cast<uint8_t>(e1_pos))) caps |= (1ULL << e1_pos);
    }
    if (e2_pos >= 0 && can_atk_e2 && ((touched_occ >> e2_pos) & 1ULL) != 0ULL) {
        if (!is_camp_idx(static_cast<uint8_t>(e2_pos))) caps |= (1ULL << e2_pos);
    }
    return caps;
}

// 枚举所有在空移动下可一步到达 target_sq 的合法空起点掩码（利用公路与空铁路无向连通对称性）
inline uint64_t gen_empty_predecessors_mask(int target_sq,
                                            uint8_t mover_kind,
                                            uint8_t cfg_bits,
                                            uint64_t other_occupied) {
    uint8_t probe_cfg = cfg_bits & static_cast<uint8_t>(~CFG_HQ_LOCKS);
    uint64_t emp = 0ULL, occ = 0ULL;
    if (mover_kind == KIND_GONG && (cfg_bits & CFG_ENG_TURNS) != 0 &&
        !is_rail_idx(static_cast<uint8_t>(target_sq))) {
        // 若 target_sq 不在铁路上，工兵只能从相邻公路格一步走入 target_sq（不可从铁路飞入非铁路格）
        const CellNeighbors& nb = get_road_neighbors()[target_sq];
        for (int i = 0; i < nb.count; ++i) {
            int np = nb.neighbors[i];
            if (((other_occupied >> np) & 1ULL) == 0ULL) emp |= (1ULL << np);
        }
    } else {
        gen_reach_masks(target_sq, mover_kind, probe_cfg, other_occupied, &emp, &occ);
    }
    if ((cfg_bits & CFG_HQ_LOCKS) != 0) {
        emp &= ~HQ_MASK;
    }
    return emp;
}

// 检查当一方变为 0 机动子后，对手单子（或双子）是否至少存在 1 步合法动作
inline bool side_has_any_action_vs_zero_mob(int p1,
                                            uint8_t k1,
                                            int p2,
                                            uint8_t k2,
                                            uint8_t cfg_bits,
                                            int my_flag_sq,
                                            int opp_flag_sq,
                                            uint64_t my_mines,
                                            uint64_t opp_mines,
                                            uint8_t opp_dead_mines_now) {
    uint64_t base_occ = my_mines | opp_mines;
    if (my_flag_sq >= 0) base_occ |= (1ULL << my_flag_sq);
    if (opp_flag_sq >= 0) base_occ |= (1ULL << opp_flag_sq);
    if (p1 >= 0) base_occ |= (1ULL << p1);
    if (p2 >= 0) base_occ |= (1ULL << p2);

    auto check_one = [&](int sq, uint8_t kind) -> bool {
        if (sq < 0) return false;
        uint64_t emp = 0ULL, occ = 0ULL;
        gen_reach_masks(sq, kind, cfg_bits, base_occ, &emp, &occ);
        if (emp != 0ULL) return true;
        bool f_ok = can_take_enemy_flag(kind, cfg_bits, opp_dead_mines_now);
        uint64_t caps = filter_legal_captures(occ, kind, f_ok, opp_flag_sq, opp_mines, -1, false);
        return caps != 0ULL;
    };
    return check_one(p1, k1) || check_one(p2, k2);
}

struct IrrevSummary {
    int best_win_dtm{999};
    bool has_draw{false};
    int max_loss_dtm{-1};
    int cap_count{0};

    inline void add_immediate_win() {
        cap_count++;
        best_win_dtm = 1;
    }

    // 转移到对手行动的已解状态，opp_v 为对手视角编码值（0=和, >0=对手胜 dtm=opp_v-1, <0=对手败 dtm=-opp_v-1）
    inline void add_child_val(int8_t opp_v) {
        cap_count++;
        if (opp_v == 0) {
            has_draw = true;
        } else if (opp_v < 0) {
            int d = (-opp_v - 1) + 1;
            if (d < best_win_dtm) best_win_dtm = d;
        } else {
            int d = (opp_v - 1) + 1;
            if (d > max_loss_dtm) max_loss_dtm = d;
        }
    }
};

inline void finalize_init_node(uint32_t u,
                               int empty_cnt,
                               const IrrevSummary& ir,
                               std::vector<int8_t>& val,
                               std::vector<uint8_t>& rem_deg,
                               std::vector<int8_t>& min_loss_floor,
                               std::vector<int8_t>& cap_win_ub,
                               std::array<std::vector<uint32_t>, MAX_DTM + 2>& buckets) {
    if (empty_cnt == 0 && ir.cap_count == 0) {
        val[u] = -1;  // dtm = 0 立即困毙
        buckets[0].push_back(u);
    } else if (ir.best_win_dtm == 1) {
        val[u] = 2;   // dtm = 1 一步绝杀
        buckets[1].push_back(u);
    } else if (ir.best_win_dtm <= MAX_DTM) {
        if (empty_cnt == 0) {
            val[u] = static_cast<int8_t>(ir.best_win_dtm + 1);
            buckets[ir.best_win_dtm].push_back(u);
        } else {
            cap_win_ub[u] = static_cast<int8_t>(ir.best_win_dtm);
            buckets[ir.best_win_dtm].push_back(u);
            rem_deg[u] = 255;  // 已有必胜吃子/排雷保底，绝不会沦为必败
        }
    } else if (ir.has_draw) {
        rem_deg[u] = 255;      // 已有理论必和逃生口，绝不会沦为必败
    } else {
        if (empty_cnt == 0) {
            int ld = std::min(MAX_DTM, std::max(0, ir.max_loss_dtm));
            val[u] = static_cast<int8_t>(-(ld + 1));
            buckets[ld].push_back(u);
        } else {
            rem_deg[u] = static_cast<uint8_t>(empty_cnt);
            min_loss_floor[u] = static_cast<int8_t>(std::min(MAX_DTM, ir.max_loss_dtm));
        }
    }
}

// ================================================================ 广义 1v1 精确表

struct Table1v1Gen {
    std::vector<int8_t> val;  // 60 * 60 * 2 = 7,200
};

struct Key1v1Gen {
    uint64_t mines_a;
    uint64_t mines_b;
    uint8_t flag_a;
    uint8_t flag_b;
    uint8_t dead_mines_a;
    uint8_t dead_mines_b;
    uint8_t kind_a;
    uint8_t kind_b;
    uint8_t rel;
    uint8_t cfg_bits;

    bool operator==(const Key1v1Gen& o) const {
        return mines_a == o.mines_a && mines_b == o.mines_b &&
               flag_a == o.flag_a && flag_b == o.flag_b &&
               dead_mines_a == o.dead_mines_a && dead_mines_b == o.dead_mines_b &&
               kind_a == o.kind_a && kind_b == o.kind_b &&
               rel == o.rel && cfg_bits == o.cfg_bits;
    }
};

std::shared_ptr<const Table1v1Gen> get_1v1_general_cached(const Key1v1Gen& key);

std::shared_ptr<const Table1v1Gen> solve_1v1_general(const Key1v1Gen& k) {
    constexpr uint32_t N = 60U * 60U * 2U;
    auto tab = std::make_shared<Table1v1Gen>();
    tab->val.assign(N, 0);

    // 预先获取工兵挖掉 1 颗敌雷后的下一层 1v1 子表（最多 3 + 3 = 6 张，记忆化缓存）
    std::array<std::pair<int, std::shared_ptr<const Table1v1Gen>>, 4> sub_dig_b{};
    int n_sub_b = 0;
    if (k.kind_a == KIND_GONG && k.mines_b != 0ULL) {
        uint64_t mb = k.mines_b;
        while (mb != 0ULL && n_sub_b < 4) {
            int msq = ctz64(mb);
            mb &= (mb - 1ULL);
            Key1v1Gen subk = k;
            subk.mines_b &= ~(1ULL << msq);
            subk.dead_mines_b = static_cast<uint8_t>(std::min(3, static_cast<int>(k.dead_mines_b) + 1));
            sub_dig_b[n_sub_b++] = {msq, get_1v1_general_cached(subk)};
        }
    }

    std::array<std::pair<int, std::shared_ptr<const Table1v1Gen>>, 4> sub_dig_a{};
    int n_sub_a = 0;
    if (k.kind_b == KIND_GONG && k.mines_a != 0ULL) {
        uint64_t ma = k.mines_a;
        while (ma != 0ULL && n_sub_a < 4) {
            int msq = ctz64(ma);
            ma &= (ma - 1ULL);
            Key1v1Gen subk = k;
            subk.mines_a &= ~(1ULL << msq);
            subk.dead_mines_a = static_cast<uint8_t>(std::min(3, static_cast<int>(k.dead_mines_a) + 1));
            sub_dig_a[n_sub_a++] = {msq, get_1v1_general_cached(subk)};
        }
    }

    const uint64_t static_impassable =
        k.mines_a | k.mines_b | (1ULL << k.flag_a) | (1ULL << k.flag_b);
    const bool a_can_atk_b = (k.rel >= 1);
    const bool b_can_atk_a = (k.rel <= 1);
    const bool a_can_flag = can_take_enemy_flag(k.kind_a, k.cfg_bits, k.dead_mines_b);
    const bool b_can_flag = can_take_enemy_flag(k.kind_b, k.cfg_bits, k.dead_mines_a);

    std::vector<uint8_t> rem_deg(N, 0);
    std::vector<int8_t> min_loss_floor(N, -1);
    std::vector<int8_t> cap_win_ub(N, 0);
    std::array<std::vector<uint32_t>, MAX_DTM + 2> buckets;

    for (int pa = 0; pa < 60; ++pa) {
        if (((static_impassable >> pa) & 1ULL) != 0ULL) continue;
        for (int pb = 0; pb < 60; ++pb) {
            if (pb == pa || ((static_impassable >> pb) & 1ULL) != 0ULL) continue;
            const uint64_t all_occ = static_impassable | (1ULL << pa) | (1ULL << pb);

            // turn = 0 (A 走)
            {
                uint32_t u0 = static_cast<uint32_t>(((pa * 60 + pb) << 1) | 0);
                uint64_t emp = 0ULL, occ = 0ULL;
                gen_reach_masks(pa, k.kind_a, k.cfg_bits, all_occ, &emp, &occ);
                uint64_t caps = filter_legal_captures(
                    occ, k.kind_a, a_can_flag, k.flag_b, k.mines_b, pb, a_can_atk_b);

                IrrevSummary ir;
                if (((caps >> k.flag_b) & 1ULL) != 0ULL || ((caps >> pb) & 1ULL) != 0ULL) {
                    // 一步拔旗 或 吃/炸掉唯一敌机动子 -> dtm=1 必胜
                    ir.add_immediate_win();
                } else if (caps != 0ULL) {
                    uint64_t c_rem = caps;
                    while (c_rem != 0ULL) {
                        int msq = ctz64(c_rem);
                        c_rem &= (c_rem - 1ULL);
                        if (k.kind_a == KIND_GONG) {
                            for (int si = 0; si < n_sub_b; ++si) {
                                if (sub_dig_b[si].first == msq) {
                                    int8_t v_opp = sub_dig_b[si].second->val[((msq * 60 + pb) << 1) | 1];
                                    ir.add_child_val(v_opp);
                                    break;
                                }
                            }
                        } else if (k.kind_a == KIND_ZHA) {
                            // 炸弹撞敌雷同尽 -> A 剩 0 机动子，轮 B 走
                            uint64_t new_mb = k.mines_b & ~(1ULL << msq);
                            bool b_moves = side_has_any_action_vs_zero_mob(
                                pb, k.kind_b, -1, KIND_NORMAL, k.cfg_bits,
                                k.flag_b, k.flag_a, new_mb, k.mines_a, k.dead_mines_a);
                            if (!b_moves) {
                                ir.add_immediate_win();
                            } else {
                                ir.add_child_val(2);  // B win in 1 -> A loss in 2
                            }
                        }
                    }
                }
                finalize_init_node(u0, popcount64(emp), ir, tab->val, rem_deg, min_loss_floor, cap_win_ub, buckets);
            }

            // turn = 1 (B 走)
            {
                uint32_t u1 = static_cast<uint32_t>(((pa * 60 + pb) << 1) | 1);
                uint64_t emp = 0ULL, occ = 0ULL;
                gen_reach_masks(pb, k.kind_b, k.cfg_bits, all_occ, &emp, &occ);
                uint64_t caps = filter_legal_captures(
                    occ, k.kind_b, b_can_flag, k.flag_a, k.mines_a, pa, b_can_atk_a);

                IrrevSummary ir;
                if (((caps >> k.flag_a) & 1ULL) != 0ULL || ((caps >> pa) & 1ULL) != 0ULL) {
                    ir.add_immediate_win();
                } else if (caps != 0ULL) {
                    uint64_t c_rem = caps;
                    while (c_rem != 0ULL) {
                        int msq = ctz64(c_rem);
                        c_rem &= (c_rem - 1ULL);
                        if (k.kind_b == KIND_GONG) {
                            for (int si = 0; si < n_sub_a; ++si) {
                                if (sub_dig_a[si].first == msq) {
                                    int8_t v_opp = sub_dig_a[si].second->val[((pa * 60 + msq) << 1) | 0];
                                    ir.add_child_val(v_opp);
                                    break;
                                }
                            }
                        } else if (k.kind_b == KIND_ZHA) {
                            uint64_t new_ma = k.mines_a & ~(1ULL << msq);
                            bool a_moves = side_has_any_action_vs_zero_mob(
                                pa, k.kind_a, -1, KIND_NORMAL, k.cfg_bits,
                                k.flag_a, k.flag_b, new_ma, k.mines_b, k.dead_mines_b);
                            if (!a_moves) {
                                ir.add_immediate_win();
                            } else {
                                ir.add_child_val(2);
                            }
                        }
                    }
                }
                finalize_init_node(u1, popcount64(emp), ir, tab->val, rem_deg, min_loss_floor, cap_win_ub, buckets);
            }
        }
    }

    for (int d = 0; d <= MAX_DTM; ++d) {
        for (size_t qi = 0; qi < buckets[d].size(); ++qi) {
            uint32_t u = buckets[d][qi];
            if (tab->val[u] == 0 && cap_win_ub[u] == d) {
                tab->val[u] = static_cast<int8_t>(d + 1);
            }
            int8_t vu = tab->val[u];
            if (vu == 0) continue;
            int cur_d = (vu > 0) ? (vu - 1) : (-vu - 1);
            if (cur_d != d || d >= MAX_DTM) continue;

            int turn = static_cast<int>(u & 1U);
            int idx_pair = static_cast<int>(u >> 1);
            int pa = idx_pair / 60;
            int pb = idx_pair % 60;

            int prev_turn = 1 - turn;
            int moved_to = (prev_turn == 0) ? pa : pb;
            int fixed_other = (prev_turn == 0) ? pb : pa;
            uint8_t mover_kind = (prev_turn == 0) ? k.kind_a : k.kind_b;

            uint64_t other_occ = static_impassable | (1ULL << fixed_other);
            uint64_t preds = gen_empty_predecessors_mask(moved_to, mover_kind, k.cfg_bits, other_occ);

            while (preds != 0ULL) {
                int prev_sq = ctz64(preds);
                preds &= (preds - 1ULL);
                int ppa = (prev_turn == 0) ? prev_sq : pa;
                int ppb = (prev_turn == 0) ? pb : prev_sq;
                uint32_t v = static_cast<uint32_t>(((ppa * 60 + ppb) << 1) | prev_turn);
                if (tab->val[v] != 0) continue;

                if (vu < 0) {
                    int nd = d + 1;
                    tab->val[v] = static_cast<int8_t>(nd + 1);
                    buckets[nd].push_back(v);
                } else {
                    if (rem_deg[v] > 0 && rem_deg[v] < 250) {
                        rem_deg[v]--;
                        if (rem_deg[v] == 0) {
                            int nd = d + 1;
                            if (min_loss_floor[v] > nd) nd = min_loss_floor[v];
                            if (nd <= MAX_DTM) {
                                tab->val[v] = static_cast<int8_t>(-(nd + 1));
                                buckets[nd].push_back(v);
                            }
                        }
                    }
                }
            }
        }
    }
    return tab;
}

std::shared_ptr<const Table1v1Gen> get_1v1_general_cached(const Key1v1Gen& key) {
    static std::shared_mutex mtx;
    static std::list<std::pair<Key1v1Gen, std::shared_ptr<const Table1v1Gen>>> lru;
    {
        std::shared_lock<std::shared_mutex> rlock(mtx);
        for (const auto& kv : lru) {
            if (kv.first == key) return kv.second;
        }
    }
    auto solved = solve_1v1_general(key);
    {
        std::unique_lock<std::shared_mutex> wlock(mtx);
        for (const auto& kv : lru) {
            if (kv.first == key) return kv.second;
        }
        lru.emplace_front(key, solved);
        if (lru.size() > 128) lru.pop_back();
    }
    return solved;
}

// ================================================================ 广义 2v1 精确表

struct SymPairTables {
    std::array<std::array<int16_t, 60>, 60> to_pair{};
    std::array<uint8_t, 1770> p1_of{};
    std::array<uint8_t, 1770> p2_of{};

    SymPairTables() {
        for (auto& row : to_pair) row.fill(-1);
        int idx = 0;
        for (int i = 0; i < 60; ++i) {
            for (int j = i + 1; j < 60; ++j) {
                to_pair[i][j] = static_cast<int16_t>(idx);
                to_pair[j][i] = static_cast<int16_t>(idx);
                p1_of[idx] = static_cast<uint8_t>(i);
                p2_of[idx] = static_cast<uint8_t>(j);
                ++idx;
            }
        }
    }
};

const SymPairTables& sym_pairs() {
    static const SymPairTables kTab;
    return kTab;
}

struct Table2v1Gen {
    bool symmetric{false};
    std::vector<int8_t> val;  // 212,400 (symmetric) 或 432,000 (asymmetric)

    int8_t lookup(int p1, int p2, int pd, int turn) const {
        if (symmetric) {
            int pair_id = sym_pairs().to_pair[p1][p2];
            if (pair_id < 0) return 0;
            return val[((pair_id * 60 + pd) << 1) | turn];
        }
        return val[(((p1 * 60 + p2) * 60 + pd) << 1) | turn];
    }
};

struct Key2v1Gen {
    uint64_t mines_atk;
    uint64_t mines_def;
    uint8_t flag_atk;
    uint8_t flag_def;
    uint8_t dead_mines_atk;
    uint8_t dead_mines_def;
    uint8_t kind1;
    uint8_t kind2;
    uint8_t kind_d;
    uint8_t rel1;
    uint8_t rel2;
    uint8_t cfg_bits;

    bool operator==(const Key2v1Gen& o) const {
        return mines_atk == o.mines_atk && mines_def == o.mines_def &&
               flag_atk == o.flag_atk && flag_def == o.flag_def &&
               dead_mines_atk == o.dead_mines_atk && dead_mines_def == o.dead_mines_def &&
               kind1 == o.kind1 && kind2 == o.kind2 && kind_d == o.kind_d &&
               rel1 == o.rel1 && rel2 == o.rel2 && cfg_bits == o.cfg_bits;
    }
};

std::shared_ptr<const Table2v1Gen> get_2v1_general_cached(const Key2v1Gen& key);

std::shared_ptr<const Table2v1Gen> solve_2v1_general(const Key2v1Gen& k) {
    const bool sym = (k.kind1 == k.kind2) && (k.rel1 == k.rel2);
    const auto& sp = sym_pairs();
    const uint32_t N = sym ? (1770U * 60U * 2U) : (60U * 60U * 60U * 2U);

    auto tab = std::make_shared<Table2v1Gen>();
    tab->symmetric = sym;
    tab->val.assign(N, 0);

    // 1) 预获取守方吃掉 A1 或 A2 后降维进入的 1v1 子表
    Key1v1Gen k1_rem2{k.mines_atk, k.mines_def, k.flag_atk, k.flag_def,
                      k.dead_mines_atk, k.dead_mines_def, k.kind2, k.kind_d, k.rel2, k.cfg_bits};
    Key1v1Gen k1_rem1{k.mines_atk, k.mines_def, k.flag_atk, k.flag_def,
                      k.dead_mines_atk, k.dead_mines_def, k.kind1, k.kind_d, k.rel1, k.cfg_bits};
    auto tb1_rem2 = get_1v1_general_cached(k1_rem2);
    auto tb1_rem1 = sym ? tb1_rem2 : get_1v1_general_cached(k1_rem1);

    // 2) 预获取攻方炸弹 (A1 或 A2) 炸掉守方某颗地雷后降维进入的 1v1 子表
    std::array<std::pair<int, std::shared_ptr<const Table1v1Gen>>, 4> bomb1_clear_def{};
    int n_bomb1_def = 0;
    if (k.kind1 == KIND_ZHA && k.mines_def != 0ULL) {
        uint64_t md = k.mines_def;
        while (md != 0ULL && n_bomb1_def < 4) {
            int msq = ctz64(md);
            md &= (md - 1ULL);
            Key1v1Gen bk = k1_rem2;
            bk.mines_b &= ~(1ULL << msq);
            bk.dead_mines_b = static_cast<uint8_t>(std::min(3, static_cast<int>(k.dead_mines_def) + 1));
            bomb1_clear_def[n_bomb1_def++] = {msq, get_1v1_general_cached(bk)};
        }
    }

    std::array<std::pair<int, std::shared_ptr<const Table1v1Gen>>, 4> bomb2_clear_def{};
    int n_bomb2_def = 0;
    if (k.kind2 == KIND_ZHA && k.mines_def != 0ULL) {
        if (sym) {
            bomb2_clear_def = bomb1_clear_def;
            n_bomb2_def = n_bomb1_def;
        } else {
            uint64_t md = k.mines_def;
            while (md != 0ULL && n_bomb2_def < 4) {
                int msq = ctz64(md);
                md &= (md - 1ULL);
                Key1v1Gen bk = k1_rem1;
                bk.mines_b &= ~(1ULL << msq);
                bk.dead_mines_b = static_cast<uint8_t>(std::min(3, static_cast<int>(k.dead_mines_def) + 1));
                bomb2_clear_def[n_bomb2_def++] = {msq, get_1v1_general_cached(bk)};
            }
        }
    }

    // 3) 预获取攻方工兵或守方工兵挖掉 1 颗地雷后降维进入的下一层 2v1 子表
    std::array<std::pair<int, std::shared_ptr<const Table2v1Gen>>, 4> gong_atk_dig_def{};
    int n_gong_atk_dig = 0;
    if ((k.kind1 == KIND_GONG || k.kind2 == KIND_GONG) && k.mines_def != 0ULL) {
        uint64_t md = k.mines_def;
        while (md != 0ULL && n_gong_atk_dig < 4) {
            int msq = ctz64(md);
            md &= (md - 1ULL);
            Key2v1Gen gk = k;
            gk.mines_def &= ~(1ULL << msq);
            gk.dead_mines_def = static_cast<uint8_t>(std::min(3, static_cast<int>(k.dead_mines_def) + 1));
            gong_atk_dig_def[n_gong_atk_dig++] = {msq, get_2v1_general_cached(gk)};
        }
    }

    std::array<std::pair<int, std::shared_ptr<const Table2v1Gen>>, 4> gong_def_dig_atk{};
    int n_gong_def_dig = 0;
    if (k.kind_d == KIND_GONG && k.mines_atk != 0ULL) {
        uint64_t ma = k.mines_atk;
        while (ma != 0ULL && n_gong_def_dig < 4) {
            int msq = ctz64(ma);
            ma &= (ma - 1ULL);
            Key2v1Gen gk = k;
            gk.mines_atk &= ~(1ULL << msq);
            gk.dead_mines_atk = static_cast<uint8_t>(std::min(3, static_cast<int>(k.dead_mines_atk) + 1));
            gong_def_dig_atk[n_gong_def_dig++] = {msq, get_2v1_general_cached(gk)};
        }
    }

    const uint64_t static_impassable =
        k.mines_atk | k.mines_def | (1ULL << k.flag_atk) | (1ULL << k.flag_def);

    // 预计算守方与单枚攻方棋子同归于尽后，剩余那枚攻方棋子是否有任何合法步
    std::array<bool, 60> has_1p_move_1{};
    std::array<bool, 60> has_1p_move_2{};
    for (int sq = 0; sq < 60; ++sq) {
        if (((static_impassable >> sq) & 1ULL) == 0ULL) {
            has_1p_move_1[sq] = side_has_any_action_vs_zero_mob(
                sq, k.kind1, -1, KIND_NORMAL, k.cfg_bits,
                k.flag_atk, k.flag_def, k.mines_atk, k.mines_def, k.dead_mines_def);
            has_1p_move_2[sq] = sym ? has_1p_move_1[sq] : side_has_any_action_vs_zero_mob(
                sq, k.kind2, -1, KIND_NORMAL, k.cfg_bits,
                k.flag_atk, k.flag_def, k.mines_atk, k.mines_def, k.dead_mines_def);
        }
    }

    std::vector<uint8_t> rem_deg(N, 0);
    std::vector<int8_t> min_loss_floor(N, -1);
    std::vector<int8_t> cap_win_ub(N, 0);
    std::array<std::vector<uint32_t>, MAX_DTM + 2> buckets;

    auto encode_state = [&](int a1, int a2, int pd, int turn) -> uint32_t {
        if (sym) {
            int pid = sp.to_pair[a1][a2];
            return static_cast<uint32_t>(((pid * 60 + pd) << 1) | turn);
        }
        return static_cast<uint32_t>((((a1 * 60 + a2) * 60 + pd) << 1) | turn);
    };

    const bool a1_can_atk = (k.rel1 >= 1);
    const bool a2_can_atk = (k.rel2 >= 1);
    const bool d_can_atk1 = (k.rel1 <= 1);
    const bool d_can_atk2 = (k.rel2 <= 1);
    const bool a1_can_flag = can_take_enemy_flag(k.kind1, k.cfg_bits, k.dead_mines_def);
    const bool a2_can_flag = can_take_enemy_flag(k.kind2, k.cfg_bits, k.dead_mines_def);
    const bool d_can_flag = can_take_enemy_flag(k.kind_d, k.cfg_bits, k.dead_mines_atk);

    auto init_pair = [&](int p1, int p2) {
        for (int pd = 0; pd < 60; ++pd) {
            if (pd == p1 || pd == p2 || ((static_impassable >> pd) & 1ULL) != 0ULL) continue;
            const uint64_t all_occ = static_impassable | (1ULL << p1) | (1ULL << p2) | (1ULL << pd);

            // 1) turn = 0 (攻方双子行动)
            {
                uint32_t u0 = encode_state(p1, p2, pd, 0);
                uint64_t emp1 = 0ULL, occ1 = 0ULL;
                uint64_t emp2 = 0ULL, occ2 = 0ULL;
                gen_reach_masks(p1, k.kind1, k.cfg_bits, all_occ, &emp1, &occ1);
                gen_reach_masks(p2, k.kind2, k.cfg_bits, all_occ, &emp2, &occ2);

                uint64_t caps1 = filter_legal_captures(
                    occ1, k.kind1, a1_can_flag, k.flag_def, k.mines_def, pd, a1_can_atk);
                uint64_t caps2 = filter_legal_captures(
                    occ2, k.kind2, a2_can_flag, k.flag_def, k.mines_def, pd, a2_can_atk);

                IrrevSummary ir;
                uint64_t win_mask = (1ULL << pd) | (1ULL << k.flag_def);
                if (((caps1 | caps2) & win_mask) != 0ULL) {
                    ir.add_immediate_win();
                } else {
                    // 处理 A1 挖雷或炸雷
                    uint64_t c1 = caps1;
                    while (c1 != 0ULL) {
                        int msq = ctz64(c1);
                        c1 &= (c1 - 1ULL);
                        if (k.kind1 == KIND_GONG) {
                            for (int si = 0; si < n_gong_atk_dig; ++si) {
                                if (gong_atk_dig_def[si].first == msq) {
                                    int8_t v_opp = gong_atk_dig_def[si].second->lookup(msq, p2, pd, 1);
                                    ir.add_child_val(v_opp);
                                    break;
                                }
                            }
                        } else if (k.kind1 == KIND_ZHA) {
                            for (int si = 0; si < n_bomb1_def; ++si) {
                                if (bomb1_clear_def[si].first == msq) {
                                    int8_t v_opp = bomb1_clear_def[si].second->val[((p2 * 60 + pd) << 1) | 1];
                                    ir.add_child_val(v_opp);
                                    break;
                                }
                            }
                        }
                    }
                    // 处理 A2 挖雷或炸雷
                    uint64_t c2 = caps2;
                    while (c2 != 0ULL) {
                        int msq = ctz64(c2);
                        c2 &= (c2 - 1ULL);
                        if (k.kind2 == KIND_GONG) {
                            for (int si = 0; si < n_gong_atk_dig; ++si) {
                                if (gong_atk_dig_def[si].first == msq) {
                                    int8_t v_opp = gong_atk_dig_def[si].second->lookup(p1, msq, pd, 1);
                                    ir.add_child_val(v_opp);
                                    break;
                                }
                            }
                        } else if (k.kind2 == KIND_ZHA) {
                            for (int si = 0; si < n_bomb2_def; ++si) {
                                if (bomb2_clear_def[si].first == msq) {
                                    int8_t v_opp = bomb2_clear_def[si].second->val[((p1 * 60 + pd) << 1) | 1];
                                    ir.add_child_val(v_opp);
                                    break;
                                }
                            }
                        }
                    }
                }
                int empty_cnt = popcount64(emp1) + popcount64(emp2);
                finalize_init_node(u0, empty_cnt, ir, tab->val, rem_deg, min_loss_floor, cap_win_ub, buckets);
            }

            // 2) turn = 1 (守方单子行动)
            {
                uint32_t u1 = encode_state(p1, p2, pd, 1);
                uint64_t emp_d = 0ULL, occ_d = 0ULL;
                gen_reach_masks(pd, k.kind_d, k.cfg_bits, all_occ, &emp_d, &occ_d);
                uint64_t caps_d = filter_legal_captures(
                    occ_d, k.kind_d, d_can_flag, k.flag_atk, k.mines_atk, p1, d_can_atk1, p2, d_can_atk2);

                IrrevSummary ir;
                if (((caps_d >> k.flag_atk) & 1ULL) != 0ULL) {
                    ir.add_immediate_win();
                } else {
                    auto eval_def_hit_atk = [&](int target_p, int other_p, uint8_t rel_t,
                                                bool other_has_move, const Table1v1Gen& tb_other) {
                        if (rel_t == 1) {
                            // 同归于尽：攻方仅剩 other_p 且轮攻方走
                            if (!other_has_move) {
                                ir.add_immediate_win();
                            } else {
                                ir.add_child_val(2);  // 攻方 win in 1 -> 守方 loss in 2
                            }
                        } else {
                            int8_t v_opp = tb_other.val[((other_p * 60 + target_p) << 1) | 0];
                            ir.add_child_val(v_opp);
                        }
                    };

                    if (((caps_d >> p1) & 1ULL) != 0ULL) {
                        eval_def_hit_atk(p1, p2, k.rel1, has_1p_move_2[p2], *tb1_rem2);
                    }
                    if (((caps_d >> p2) & 1ULL) != 0ULL) {
                        eval_def_hit_atk(p2, p1, k.rel2, has_1p_move_1[p1], *tb1_rem1);
                    }

                    // 守方挖雷或炸雷
                    uint64_t mine_caps = caps_d & k.mines_atk;
                    while (mine_caps != 0ULL) {
                        int msq = ctz64(mine_caps);
                        mine_caps &= (mine_caps - 1ULL);
                        if (k.kind_d == KIND_GONG) {
                            for (int si = 0; si < n_gong_def_dig; ++si) {
                                if (gong_def_dig_atk[si].first == msq) {
                                    int8_t v_opp = gong_def_dig_atk[si].second->lookup(p1, p2, msq, 0);
                                    ir.add_child_val(v_opp);
                                    break;
                                }
                            }
                        } else if (k.kind_d == KIND_ZHA) {
                            // 守方单炸弹撞攻方地雷同尽 -> 守方剩 0 机动子，轮攻方 (p1, p2) 走
                            uint64_t new_ma = k.mines_atk & ~(1ULL << msq);
                            bool atk_moves = side_has_any_action_vs_zero_mob(
                                p1, k.kind1, p2, k.kind2, k.cfg_bits,
                                k.flag_atk, k.flag_def, new_ma, k.mines_def, k.dead_mines_def);
                            if (!atk_moves) {
                                ir.add_immediate_win();
                            } else {
                                ir.add_child_val(2);
                            }
                        }
                    }
                }
                finalize_init_node(u1, popcount64(emp_d), ir, tab->val, rem_deg, min_loss_floor, cap_win_ub, buckets);
            }
        }
    };

    if (sym) {
        for (int pid = 0; pid < 1770; ++pid) {
            int p1 = sp.p1_of[pid];
            int p2 = sp.p2_of[pid];
            if (((static_impassable >> p1) & 1ULL) != 0ULL || ((static_impassable >> p2) & 1ULL) != 0ULL) continue;
            init_pair(p1, p2);
        }
    } else {
        for (int p1 = 0; p1 < 60; ++p1) {
            if (((static_impassable >> p1) & 1ULL) != 0ULL) continue;
            for (int p2 = 0; p2 < 60; ++p2) {
                if (p2 == p1 || ((static_impassable >> p2) & 1ULL) != 0ULL) continue;
                init_pair(p1, p2);
            }
        }
    }

    for (int d = 0; d <= MAX_DTM; ++d) {
        for (size_t qi = 0; qi < buckets[d].size(); ++qi) {
            uint32_t u = buckets[d][qi];
            if (tab->val[u] == 0 && cap_win_ub[u] == d) {
                tab->val[u] = static_cast<int8_t>(d + 1);
            }
            int8_t vu = tab->val[u];
            if (vu == 0) continue;
            int cur_d = (vu > 0) ? (vu - 1) : (-vu - 1);
            if (cur_d != d || d >= MAX_DTM) continue;

            int turn = static_cast<int>(u & 1U);
            uint32_t body = u >> 1;
            int p1, p2, pd;
            if (sym) {
                pd = static_cast<int>(body % 60U);
                int pid = static_cast<int>(body / 60U);
                p1 = sp.p1_of[pid];
                p2 = sp.p2_of[pid];
            } else {
                pd = static_cast<int>(body % 60U);
                uint32_t rem = body / 60U;
                p2 = static_cast<int>(rem % 60U);
                p1 = static_cast<int>(rem / 60U);
            }

            auto relax_pred = [&](uint32_t v) {
                if (tab->val[v] != 0) return;
                if (vu < 0) {
                    int nd = d + 1;
                    tab->val[v] = static_cast<int8_t>(nd + 1);
                    buckets[nd].push_back(v);
                } else {
                    if (rem_deg[v] > 0 && rem_deg[v] < 250) {
                        rem_deg[v]--;
                        if (rem_deg[v] == 0) {
                            int nd = d + 1;
                            if (min_loss_floor[v] > nd) nd = min_loss_floor[v];
                            if (nd <= MAX_DTM) {
                                tab->val[v] = static_cast<int8_t>(-(nd + 1));
                                buckets[nd].push_back(v);
                            }
                        }
                    }
                }
            };

            if (turn == 1) {
                uint64_t occ_for_1 = static_impassable | (1ULL << p2) | (1ULL << pd);
                uint64_t preds1 = gen_empty_predecessors_mask(p1, k.kind1, k.cfg_bits, occ_for_1);
                while (preds1 != 0ULL) {
                    int prev1 = ctz64(preds1);
                    preds1 &= (preds1 - 1ULL);
                    relax_pred(encode_state(prev1, p2, pd, 0));
                }
                uint64_t occ_for_2 = static_impassable | (1ULL << p1) | (1ULL << pd);
                uint64_t preds2 = gen_empty_predecessors_mask(p2, k.kind2, k.cfg_bits, occ_for_2);
                while (preds2 != 0ULL) {
                    int prev2 = ctz64(preds2);
                    preds2 &= (preds2 - 1ULL);
                    relax_pred(encode_state(p1, prev2, pd, 0));
                }
            } else {
                uint64_t occ_for_d = static_impassable | (1ULL << p1) | (1ULL << p2);
                uint64_t preds_d = gen_empty_predecessors_mask(pd, k.kind_d, k.cfg_bits, occ_for_d);
                while (preds_d != 0ULL) {
                    int prev_d = ctz64(preds_d);
                    preds_d &= (preds_d - 1ULL);
                    relax_pred(encode_state(p1, p2, prev_d, 1));
                }
            }
        }
    }
    return tab;
}

std::shared_ptr<const Table2v1Gen> get_2v1_general_cached(const Key2v1Gen& key) {
    static std::shared_mutex mtx;
    static std::list<std::pair<Key2v1Gen, std::shared_ptr<const Table2v1Gen>>> lru;
    {
        std::shared_lock<std::shared_mutex> rlock(mtx);
        for (const auto& kv : lru) {
            if (kv.first == key) return kv.second;
        }
    }
    auto solved = solve_2v1_general(key);
    {
        std::unique_lock<std::shared_mutex> wlock(mtx);
        for (const auto& kv : lru) {
            if (kv.first == key) return kv.second;
        }
        lru.emplace_front(key, solved);
        if (lru.size() > 64) lru.pop_back();
    }
    return solved;
}

}  // namespace

bool probe_endgame_tb_impl(const JunqiBoard& b,
                           double* out_score,
                           EndgameTBProbeResult* detail,
                           int bridge_depth) {
    if (b.is_terminal() || b.cfg.allow_suicide_attack || b.cfg.engineer_can_fly_over_pieces) {
        return false;
    }
    Color turn_color = b.my_color();
    if (turn_color == Color::NONE) return false;

    uint64_t mines_mask[2] = {0ULL, 0ULL};
    int flag_sq[2] = {-1, -1};
    int flags_cnt[2] = {0, 0};
    int cnt[2] = {0, 0};
    int pos_arr[2][3] = {{-1, -1, -1}, {-1, -1, -1}};
    Rank rk_arr[2][3] = {{Rank::EMPTY, Rank::EMPTY, Rank::EMPTY},
                         {Rank::EMPTY, Rank::EMPTY, Rank::EMPTY}};

    for (int i = 0; i < NUM_CELLS; ++i) {
        const Piece& p = b.cells[i];
        if (p.is_empty()) continue;
        if (!p.revealed) return false;
        int c = (p.color == Color::RED) ? 0 : 1;
        if (p.rank == Rank::QI) {
            flags_cnt[c]++;
            flag_sq[c] = i;
        } else if (p.rank == Rank::LEI) {
            mines_mask[c] |= (1ULL << i);
        } else {
            if (cnt[c] >= 3) return false;
            pos_arr[c][cnt[c]] = i;
            rk_arr[c][cnt[c]] = p.rank;
            cnt[c]++;
        }
    }

    if (flags_cnt[0] != 1 || flags_cnt[1] != 1) return false;
    if (cnt[0] == 0 || cnt[1] == 0) return false;

    const int turn_c = (turn_color == Color::RED) ? 0 : 1;
    const int opp_c = 1 - turn_c;

    // 2v2 / 3v2 / 3v1 精确入表前瞻桥接：
    // bridge_depth >= 1：行棋方一步吃子/同归于尽直接转入 1v1 / 2v1 逆推必胜态；
    // bridge_depth >= 2：守方 (<=2 子, <=8 合法步) 处于强制逼兑 Zugzwang，所有应着均转入逆推必败态。
    if (cnt[0] + cnt[1] > 3) {
        if (bridge_depth <= 0) return false;

        // A) 进攻方一步吃子/对兑入表必胜
        const bool can_atk_cap =
            (cnt[turn_c] == 3 && cnt[opp_c] <= 2) ||
            (cnt[turn_c] == 2 && cnt[opp_c] == 2);
        std::vector<Action> acts = b.legal_actions();
        if (can_atk_cap) {
            int best_dtm = 9999;
            for (const Action& a : acts) {
                if (a.kind != ActionKind::MOVE || b.cells[a.to].is_empty()) continue;
                JunqiBoard child = b;
                apply_expert(child, a);
                if (child.is_terminal()) {
                    if (child.winner == static_cast<int>(b.turn)) {
                        if (b.cfg.max_plies <= 0 || b.ply + 1 <= b.cfg.max_plies) {
                            best_dtm = std::min(best_dtm, 1);
                        }
                    }
                    continue;
                }
                EndgameTBProbeResult cdet{};
                // 吃子严格减少盘面总子数 (5->4 或 4->3/2)，若由 3v2 吃成 3v1 (总子数由 5 降为 4)，允许守方单子 <=4 步强制受困递推，严格 DAG 零环
                int sub_bd = (cnt[0] + cnt[1] == 5) ? 2 : 0;
                probe_endgame_tb_impl(child, nullptr, &cdet, sub_bd);
                if (cdet.hit && cdet.outcome == -1) {
                    int cand_dtm = 1 + cdet.dtm;
                    if (b.cfg.max_plies <= 0 || b.ply + cand_dtm <= b.cfg.max_plies) {
                        best_dtm = std::min(best_dtm, cand_dtm);
                    }
                }
            }
            if (best_dtm < 9999) {
                double sc = static_cast<double>(EXPERT_WIN_SCORE - (b.ply + best_dtm));
                if (detail != nullptr) {
                    detail->hit = true;
                    detail->outcome = 1;
                    detail->dtm = best_dtm;
                    detail->score = sc;
                }
                if (out_score != nullptr) *out_score = sc;
                return true;
            }
        }

        // B) 防守方 Zugzwang 逼兑必败：守方 <=2 子且合法步 <=8，每一步均落入终局败或攻方 1-ply 入表必胜
        if (bridge_depth >= 2 && cnt[turn_c] <= 2 && cnt[opp_c] >= cnt[turn_c] &&
            cnt[opp_c] <= 3 && !acts.empty() && acts.size() <= 8) {
            const int opp_seat = 1 - static_cast<int>(b.turn);
            bool all_lose = true;
            int worst_dtm = 0;
            for (const Action& d_act : acts) {
                JunqiBoard child = b;
                apply_expert(child, d_act);
                if (child.is_terminal()) {
                    if (child.winner == opp_seat &&
                        (b.cfg.max_plies <= 0 || b.ply + 1 <= b.cfg.max_plies)) {
                        worst_dtm = std::max(worst_dtm, 1);
                    } else {
                        all_lose = false;
                        break;
                    }
                    continue;
                }
                EndgameTBProbeResult cdet{};
                probe_endgame_tb_impl(child, nullptr, &cdet, 1);
                if (cdet.hit && cdet.outcome == 1) {
                    int cand_dtm = 1 + cdet.dtm;
                    if (b.cfg.max_plies <= 0 || b.ply + cand_dtm <= b.cfg.max_plies) {
                        worst_dtm = std::max(worst_dtm, cand_dtm);
                    } else {
                        all_lose = false;
                        break;
                    }
                } else {
                    all_lose = false;
                    break;
                }
            }
            if (all_lose && worst_dtm > 0) {
                double sc = -static_cast<double>(EXPERT_WIN_SCORE - (b.ply + worst_dtm));
                if (detail != nullptr) {
                    detail->hit = true;
                    detail->outcome = -1;
                    detail->dtm = worst_dtm;
                    detail->score = sc;
                }
                if (out_score != nullptr) *out_score = sc;
                return true;
            }
        }
        return false;
    }

    if (cnt[0] >= 3 || cnt[1] >= 3) return false;

    int dead_mines[2] = {0, 0};
    for (const auto& dp : b.dead) {
        if (dp.rank == Rank::LEI) {
            int c = (dp.color == Color::RED) ? 0 : 1;
            dead_mines[c]++;
        }
    }
    uint8_t dm0 = static_cast<uint8_t>(std::min(3, dead_mines[0]));
    uint8_t dm1 = static_cast<uint8_t>(std::min(3, dead_mines[1]));

    uint8_t cfg_bits = 0;
    if (b.cfg.hq_locks_pieces) cfg_bits |= CFG_HQ_LOCKS;
    if (b.cfg.engineer_rail_turns) cfg_bits |= CFG_ENG_TURNS;
    if (b.cfg.flag_gong_only) cfg_bits |= CFG_FLAG_GONG_ONLY;
    if (b.cfg.flag_needs_mines_cleared) cfg_bits |= CFG_FLAG_CLEAR_LEI;

    int8_t raw_v = 0;

    if (cnt[0] == 1 && cnt[1] == 1) {
        Key1v1Gen key{
            mines_mask[0],
            mines_mask[1],
            static_cast<uint8_t>(flag_sq[0]),
            static_cast<uint8_t>(flag_sq[1]),
            dm0,
            dm1,
            classify_kind(rk_arr[0][0]),
            classify_kind(rk_arr[1][0]),
            battle_rel(rk_arr[0][0], rk_arr[1][0]),
            cfg_bits,
        };
        auto tb = get_1v1_general_cached(key);
        raw_v = tb->val[((pos_arr[0][0] * 60 + pos_arr[1][0]) << 1) | turn_c];
    } else {
        int atk_c = (cnt[0] == 2) ? 0 : 1;
        int def_c = 1 - atk_c;
        int p1 = pos_arr[atk_c][0], p2 = pos_arr[atk_c][1];
        Rank r1 = rk_arr[atk_c][0], r2 = rk_arr[atk_c][1];
        // 稳定规范化攻方双子顺序，提高缓存命中率
        if (static_cast<int>(r1) < static_cast<int>(r2)) {
            std::swap(p1, p2);
            std::swap(r1, r2);
        }
        int pd = pos_arr[def_c][0];
        Rank rd = rk_arr[def_c][0];

        uint8_t k1 = classify_kind(r1);
        uint8_t k2 = classify_kind(r2);
        uint8_t kd = classify_kind(rd);

        // 安全阀：当双方都有工兵且可挖在盘地雷合计 > 3 时跳过 2v1 多维展开，限制单次构建 <= 8 张子表
        int diggable = ((k1 == KIND_GONG || k2 == KIND_GONG) ? popcount64(mines_mask[def_c]) : 0) +
                       ((kd == KIND_GONG) ? popcount64(mines_mask[atk_c]) : 0);
        if (diggable > 3) return false;

        Key2v1Gen key{
            mines_mask[atk_c],
            mines_mask[def_c],
            static_cast<uint8_t>(flag_sq[atk_c]),
            static_cast<uint8_t>(flag_sq[def_c]),
            (atk_c == 0) ? dm0 : dm1,
            (def_c == 0) ? dm0 : dm1,
            k1,
            k2,
            kd,
            battle_rel(r1, rd),
            battle_rel(r2, rd),
            cfg_bits,
        };
        int tb_turn = (turn_c == atk_c) ? 0 : 1;
        auto tb = get_2v1_general_cached(key);
        raw_v = tb->lookup(p1, p2, pd, tb_turn);
    }

    int outcome = (raw_v > 0) ? 1 : ((raw_v < 0) ? -1 : 0);
    int dtm = (raw_v > 0) ? (raw_v - 1) : ((raw_v < 0) ? (-raw_v - 1) : 0);

    // 70 步无吃子与总步数判和时钟安全边界校验
    if (outcome != 0 && b.cfg.no_capture_draw_plies > 0) {
        if (b.quiet + dtm > b.cfg.no_capture_draw_plies) {
            return false;
        }
    }
    if (outcome != 0 && b.cfg.max_plies > 0) {
        if (b.ply + dtm > b.cfg.max_plies) {
            return false;
        }
    }

    double sc = 0.0;
    if (outcome > 0) {
        sc = static_cast<double>(EXPERT_WIN_SCORE - (b.ply + dtm));
    } else if (outcome < 0) {
        sc = -static_cast<double>(EXPERT_WIN_SCORE - (b.ply + dtm));
    }

    if (detail != nullptr) {
        detail->hit = true;
        detail->outcome = outcome;
        detail->dtm = dtm;
        detail->score = sc;
    }
    // Syzygy 准则：仅在精确必胜/必败 (outcome != 0) 时截断搜索返回 ±(WIN_SCORE-(ply+dtm))
    if (outcome == 0) {
        return false;
    }
    if (out_score != nullptr) *out_score = sc;
    return true;
}

bool probe_endgame_tb(const JunqiBoard& b, double* out_score, EndgameTBProbeResult* detail) {
    return probe_endgame_tb_impl(b, out_score, detail, 2);
}

EndgameTBProbeResult probe_endgame_tb_blob(const std::string& blob) {
    JunqiBoard b = board_from_blob(blob);
    EndgameTBProbeResult res{};
    probe_endgame_tb(b, &res.score, &res);
    return res;
}

}  // namespace junqi
