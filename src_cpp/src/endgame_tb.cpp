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

// 生成单枚非工兵棋子在给定不可通行掩码、友军格与最多两枚敌军格下的合法落点 60 位掩码。
inline uint64_t gen_piece_moves_mask(int src,
                                     uint64_t impassable,
                                     bool hq_locks,
                                     int ally_pos,
                                     int e1_pos,
                                     bool can_atk_e1,
                                     int e2_pos = -1,
                                     bool can_atk_e2 = false) {
    if (hq_locks && is_hq_idx(src)) return 0ULL;
    uint64_t mask = 0ULL;

    const CellNeighbors& nb = get_road_neighbors()[src];
    for (int i = 0; i < nb.count; ++i) {
        int np = nb.neighbors[i];
        if (((impassable >> np) & 1ULL) != 0ULL || np == ally_pos) continue;
        if (np == e1_pos) {
            if (!is_camp_idx(np) && can_atk_e1) mask |= (1ULL << np);
        } else if (np == e2_pos) {
            if (!is_camp_idx(np) && can_atk_e2) mask |= (1ULL << np);
        } else {
            mask |= (1ULL << np);
        }
    }

    if (is_rail_idx(src)) {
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
                if (!is_rail_idx(nxt) || is_cross_blocked(static_cast<uint8_t>(cur), static_cast<uint8_t>(nxt))) {
                    break;
                }
                if (((impassable >> nxt) & 1ULL) != 0ULL || nxt == ally_pos) break;
                if (nxt == e1_pos) {
                    if (!is_camp_idx(nxt) && can_atk_e1) mask |= (1ULL << nxt);
                    break;
                }
                if (nxt == e2_pos) {
                    if (!is_camp_idx(nxt) && can_atk_e2) mask |= (1ULL << nxt);
                    break;
                }
                mask |= (1ULL << nxt);
                cr = nr;
                cc = nc;
            }
        }
    }
    return mask;
}

// 枚举所有在空移动下能一步（公路或直线铁路）到达 target_sq 的合法空起点掩码。
// 利用道路与直线铁路对称性：从 target_sq 出发做空移动探测（把其余在盘棋子视作阻挡），
// 若 hq_locks 为真，则过滤掉本身位于大本营的起点。
inline uint64_t gen_empty_predecessors_mask(int target_sq,
                                            uint64_t impassable,
                                            bool hq_locks,
                                            int occ1,
                                            int occ2 = -1) {
    uint64_t block = impassable;
    if (occ1 >= 0) block |= (1ULL << occ1);
    if (occ2 >= 0) block |= (1ULL << occ2);
    // 注意：即便 hq_locks=true 且 target_sq 是大本营，前一步从营外走入 target_sq 仍是合法的，
    // 所以此处传 hq_locks=false 生成几何邻接，再剔除位于大本营的不可动起点。
    uint64_t m = gen_piece_moves_mask(target_sq, block, false, -1, -1, false, -1, false);
    if (hq_locks) {
        constexpr uint64_t HQ_MASK = (1ULL << 1) | (1ULL << 3) | (1ULL << 56) | (1ULL << 58);
        m &= ~HQ_MASK;
    }
    return m;
}

// ---------------------------------------------------------------- 1v1 精确表
struct Table1v1 {
    // 编码：0 = 和棋；v > 0 -> 当前方必胜 (dtm = v - 1)；v < 0 -> 当前方必败 (dtm = -v - 1)
    std::array<int8_t, 60 * 60 * 2> val{};
};

struct Key1v1 {
    uint64_t impassable;
    uint8_t hq_locks;
    uint8_t rel;  // 0: A < B, 1: A == B, 2: A > B
    bool operator==(const Key1v1& o) const {
        return impassable == o.impassable && hq_locks == o.hq_locks && rel == o.rel;
    }
};

std::shared_ptr<const Table1v1> solve_1v1(uint64_t impassable, bool hq_locks, int rel) {
    auto tab = std::make_shared<Table1v1>();
    tab->val.fill(0);
    constexpr int N = 60 * 60 * 2;
    std::vector<uint8_t> rem_deg(N, 0);
    std::array<std::vector<uint32_t>, MAX_DTM + 2> buckets;

    const bool a_can_atk = (rel >= 1);
    const bool b_can_atk = (rel <= 1);

    for (int pa = 0; pa < 60; ++pa) {
        if (((impassable >> pa) & 1ULL) != 0ULL) continue;
        for (int pb = 0; pb < 60; ++pb) {
            if (pb == pa || ((impassable >> pb) & 1ULL) != 0ULL) continue;
            for (int turn = 0; turn < 2; ++turn) {
                uint32_t u = static_cast<uint32_t>(((pa * 60 + pb) << 1) | turn);
                int src = (turn == 0) ? pa : pb;
                int opp = (turn == 0) ? pb : pa;
                bool can_atk = (turn == 0) ? a_can_atk : b_can_atk;
                uint64_t m = gen_piece_moves_mask(src, impassable, hq_locks, -1, opp, can_atk);
                if (m == 0ULL) {
                    tab->val[u] = -1;  // dtm = 0
                    buckets[0].push_back(u);
                } else if (((m >> opp) & 1ULL) != 0ULL) {
                    tab->val[u] = 2;   // dtm = 1 (吃掉或同尽后对手无子可动)
                    buckets[1].push_back(u);
                } else {
                    rem_deg[u] = static_cast<uint8_t>(popcount64(m));
                }
            }
        }
    }

    for (int d = 0; d <= MAX_DTM; ++d) {
        for (size_t qi = 0; qi < buckets[d].size(); ++qi) {
            uint32_t u = buckets[d][qi];
            int8_t vu = tab->val[u];
            int cur_d = (vu > 0) ? (vu - 1) : (-vu - 1);
            if (cur_d != d || d >= MAX_DTM) continue;

            int turn = static_cast<int>(u & 1U);
            int idx_pair = static_cast<int>(u >> 1);
            int pa = idx_pair / 60;
            int pb = idx_pair % 60;

            int prev_turn = 1 - turn;
            int moved_to = (prev_turn == 0) ? pa : pb;
            int fixed_other = (prev_turn == 0) ? pb : pa;
            uint64_t preds = gen_empty_predecessors_mask(moved_to, impassable, hq_locks, fixed_other);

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
                    if (rem_deg[v] > 0) {
                        rem_deg[v]--;
                        if (rem_deg[v] == 0) {
                            int nd = d + 1;
                            tab->val[v] = static_cast<int8_t>(-(nd + 1));
                            buckets[nd].push_back(v);
                        }
                    }
                }
            }
        }
    }
    return tab;
}

std::shared_ptr<const Table1v1> get_1v1_cached(uint64_t impassable, bool hq_locks, int rel) {
    static std::shared_mutex mtx;
    static std::list<std::pair<Key1v1, std::shared_ptr<const Table1v1>>> lru;
    Key1v1 key{impassable, static_cast<uint8_t>(hq_locks ? 1 : 0), static_cast<uint8_t>(rel)};
    {
        std::shared_lock<std::shared_mutex> rlock(mtx);
        for (const auto& kv : lru) {
            if (kv.first == key) return kv.second;
        }
    }
    auto solved = solve_1v1(impassable, hq_locks, rel);
    {
        std::unique_lock<std::shared_mutex> wlock(mtx);
        for (const auto& kv : lru) {
            if (kv.first == key) return kv.second;
        }
        lru.emplace_front(key, solved);
        if (lru.size() > 48) lru.pop_back();
    }
    return solved;
}

// ---------------------------------------------------------------- 2v1 精确表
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

struct Table2v1 {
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

struct Key2v1 {
    uint64_t impassable;
    uint8_t hq_locks;
    uint8_t rel1;
    uint8_t rel2;
    bool operator==(const Key2v1& o) const {
        return impassable == o.impassable && hq_locks == o.hq_locks &&
               rel1 == o.rel1 && rel2 == o.rel2;
    }
};

std::shared_ptr<const Table2v1> solve_2v1(uint64_t impassable, bool hq_locks, int rel1, int rel2) {
    const bool sym = (rel1 == rel2);
    const auto& sp = sym_pairs();
    const uint32_t N = sym ? (1770U * 60U * 2U) : (60U * 60U * 60U * 2U);

    auto tab = std::make_shared<Table2v1>();
    tab->symmetric = sym;
    tab->val.assign(N, 0);

    auto tb1_r1 = get_1v1_cached(impassable, hq_locks, rel1);
    auto tb1_r2 = (rel1 == rel2) ? tb1_r1 : get_1v1_cached(impassable, hq_locks, rel2);

    std::array<bool, 60> has_1p_move{};
    for (int sq = 0; sq < 60; ++sq) {
        if (((impassable >> sq) & 1ULL) == 0ULL) {
            has_1p_move[sq] = (gen_piece_moves_mask(sq, impassable, hq_locks, -1, -1, false) != 0ULL);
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

    const bool a1_can_atk = (rel1 >= 1);
    const bool a2_can_atk = (rel2 >= 1);
    const bool d_can_atk1 = (rel1 <= 1);
    const bool d_can_atk2 = (rel2 <= 1);

    auto init_pair = [&](int p1, int p2) {
        for (int pd = 0; pd < 60; ++pd) {
            if (pd == p1 || pd == p2 || ((impassable >> pd) & 1ULL) != 0ULL) continue;

            // 1) turn = 0 (攻方双子行动)
            {
                uint32_t u0 = encode_state(p1, p2, pd, 0);
                uint64_t m1 = gen_piece_moves_mask(p1, impassable, hq_locks, p2, pd, a1_can_atk);
                uint64_t m2 = gen_piece_moves_mask(p2, impassable, hq_locks, p1, pd, a2_can_atk);
                int tot = popcount64(m1) + popcount64(m2);
                if (tot == 0) {
                    tab->val[u0] = -1;
                    buckets[0].push_back(u0);
                } else if ((((m1 | m2) >> pd) & 1ULL) != 0ULL) {
                    tab->val[u0] = 2;  // dtm = 1
                    buckets[1].push_back(u0);
                } else {
                    rem_deg[u0] = static_cast<uint8_t>(tot);
                }
            }

            // 2) turn = 1 (守方单子行动)
            {
                uint32_t u1 = encode_state(p1, p2, pd, 1);
                uint64_t md = gen_piece_moves_mask(pd, impassable, hq_locks, -1, p1, d_can_atk1, p2, d_can_atk2);
                if (md == 0ULL) {
                    tab->val[u1] = -1;
                    buckets[0].push_back(u1);
                } else {
                    int best_win_dtm = 999;
                    bool has_draw_escape = false;
                    int max_cap_loss_dtm = -1;

                    auto eval_def_capture = [&](int target_p, int other_p, int rel_target, const Table1v1& tb_other) {
                        if (rel_target == 1) {
                            // 同归于尽：攻方仅剩 other_p 且轮到攻方走
                            if (!has_1p_move[other_p]) {
                                best_win_dtm = std::min(best_win_dtm, 1);
                            } else {
                                max_cap_loss_dtm = std::max(max_cap_loss_dtm, 2);
                            }
                        } else {
                            // rel_target == 0：守方吃掉 target_p 落于 target_p，转入 1v1 (A=other_p, B=target_p, turn=0)
                            int8_t v1 = tb_other.val[((other_p * 60 + target_p) << 1) | 0];
                            if (v1 == 0) {
                                has_draw_escape = true;
                            } else if (v1 < 0) {
                                int d1 = (-v1 - 1) + 1;
                                best_win_dtm = std::min(best_win_dtm, d1);
                            } else {
                                int d1 = (v1 - 1) + 1;
                                max_cap_loss_dtm = std::max(max_cap_loss_dtm, d1);
                            }
                        }
                    };

                    if (((md >> p1) & 1ULL) != 0ULL) {
                        eval_def_capture(p1, p2, rel1, *tb1_r2);
                    }
                    if (((md >> p2) & 1ULL) != 0ULL) {
                        eval_def_capture(p2, p1, rel2, *tb1_r1);
                    }

                    uint64_t empty_m = md & ~((1ULL << p1) | (1ULL << p2));
                    int empty_cnt = popcount64(empty_m);

                    if (best_win_dtm == 1) {
                        tab->val[u1] = 2;
                        buckets[1].push_back(u1);
                    } else if (best_win_dtm < 999 && best_win_dtm <= MAX_DTM) {
                        if (empty_cnt == 0) {
                            tab->val[u1] = static_cast<int8_t>(best_win_dtm + 1);
                            buckets[best_win_dtm].push_back(u1);
                        } else {
                            cap_win_ub[u1] = static_cast<int8_t>(best_win_dtm);
                            buckets[best_win_dtm].push_back(u1);
                            rem_deg[u1] = 255;  // 已有必胜吃子保底，绝不会沦为必败
                        }
                    } else if (has_draw_escape) {
                        rem_deg[u1] = 255;  // 已有理论必和吃子逃生口，绝不会沦为必败
                    } else {
                        if (empty_cnt == 0) {
                            int ld = std::min(MAX_DTM, std::max(0, max_cap_loss_dtm));
                            tab->val[u1] = static_cast<int8_t>(-(ld + 1));
                            buckets[ld].push_back(u1);
                        } else {
                            rem_deg[u1] = static_cast<uint8_t>(empty_cnt);
                            min_loss_floor[u1] = static_cast<int8_t>(std::min(MAX_DTM, max_cap_loss_dtm));
                        }
                    }
                }
            }
        }
    };

    if (sym) {
        for (int pid = 0; pid < 1770; ++pid) {
            int p1 = sp.p1_of[pid];
            int p2 = sp.p2_of[pid];
            if (((impassable >> p1) & 1ULL) != 0ULL || ((impassable >> p2) & 1ULL) != 0ULL) continue;
            init_pair(p1, p2);
        }
    } else {
        for (int p1 = 0; p1 < 60; ++p1) {
            if (((impassable >> p1) & 1ULL) != 0ULL) continue;
            for (int p2 = 0; p2 < 60; ++p2) {
                if (p2 == p1 || ((impassable >> p2) & 1ULL) != 0ULL) continue;
                init_pair(p1, p2);
            }
        }
    }

    // Dial 桶式队列逆向归纳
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
                // 上一手是攻方 (turn = 0) 移动了 p1 或 p2
                uint64_t preds1 = gen_empty_predecessors_mask(p1, impassable, hq_locks, p2, pd);
                while (preds1 != 0ULL) {
                    int prev1 = ctz64(preds1);
                    preds1 &= (preds1 - 1ULL);
                    relax_pred(encode_state(prev1, p2, pd, 0));
                }
                uint64_t preds2 = gen_empty_predecessors_mask(p2, impassable, hq_locks, p1, pd);
                while (preds2 != 0ULL) {
                    int prev2 = ctz64(preds2);
                    preds2 &= (preds2 - 1ULL);
                    relax_pred(encode_state(p1, prev2, pd, 0));
                }
            } else {
                // 上一手是守方 (turn = 1) 移动了 pd
                uint64_t preds_d = gen_empty_predecessors_mask(pd, impassable, hq_locks, p1, p2);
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

std::shared_ptr<const Table2v1> get_2v1_cached(uint64_t impassable, bool hq_locks, int rel1, int rel2) {
    static std::shared_mutex mtx;
    static std::list<std::pair<Key2v1, std::shared_ptr<const Table2v1>>> lru;
    Key2v1 key{impassable, static_cast<uint8_t>(hq_locks ? 1 : 0),
               static_cast<uint8_t>(rel1), static_cast<uint8_t>(rel2)};
    {
        std::shared_lock<std::shared_mutex> rlock(mtx);
        for (const auto& kv : lru) {
            if (kv.first == key) return kv.second;
        }
    }
    auto solved = solve_2v1(impassable, hq_locks, rel1, rel2);
    {
        std::unique_lock<std::shared_mutex> wlock(mtx);
        for (const auto& kv : lru) {
            if (kv.first == key) return kv.second;
        }
        lru.emplace_front(key, solved);
        if (lru.size() > 24) lru.pop_back();
    }
    return solved;
}

inline int cmp_rank_rel(Rank a, Rank b) {
    int va = static_cast<int>(a);
    int vb = static_cast<int>(b);
    return (va > vb) ? 2 : ((va == vb) ? 1 : 0);
}

}  // namespace

bool probe_endgame_tb(const JunqiBoard& b, double* out_score, EndgameTBProbeResult* detail) {
    if (b.is_terminal() || b.cfg.allow_suicide_attack) return false;
    Color turn_color = b.my_color();
    if (turn_color == Color::NONE) return false;

    uint64_t impassable = 0ULL;
    int mines[2] = {0, 0};
    int flags[2] = {0, 0};
    int cnt[2] = {0, 0};
    int pos_arr[2][2] = {{-1, -1}, {-1, -1}};
    Rank rk_arr[2][2] = {{Rank::EMPTY, Rank::EMPTY}, {Rank::EMPTY, Rank::EMPTY}};

    for (int i = 0; i < NUM_CELLS; ++i) {
        const Piece& p = b.cells[i];
        if (p.is_empty()) continue;
        if (!p.revealed) return false;  // 仍有暗子，不查纯明残局库
        int c = (p.color == Color::RED) ? 0 : 1;
        if (p.rank == Rank::QI) {
            flags[c]++;
            impassable |= (1ULL << i);
        } else if (p.rank == Rank::LEI) {
            mines[c]++;
            impassable |= (1ULL << i);
        } else {
            if (p.rank == Rank::GONG || p.rank == Rank::ZHA) return false;
            if (cnt[c] >= 2) return false;  // 单方超过 2 枚机动子交给上层搜索
            pos_arr[c][cnt[c]] = i;
            rk_arr[c][cnt[c]] = p.rank;
            cnt[c]++;
        }
    }

    if (flags[0] != 1 || flags[1] != 1) return false;
    if (cnt[0] == 0 || cnt[1] == 0 || cnt[0] + cnt[1] > 3) return false;

    // 确认双方均永久无法拔旗（军旗与现存地雷成为永恒障碍物）
    bool r_can_flag = !b.cfg.flag_gong_only && (!b.cfg.flag_needs_mines_cleared || mines[1] == 0);
    bool b_can_flag = !b.cfg.flag_gong_only && (!b.cfg.flag_needs_mines_cleared || mines[0] == 0);
    if (r_can_flag || b_can_flag) return false;

    const int turn_c = (turn_color == Color::RED) ? 0 : 1;
    int8_t raw_v = 0;

    if (cnt[0] == 1 && cnt[1] == 1) {
        int rel = cmp_rank_rel(rk_arr[0][0], rk_arr[1][0]);
        auto tb = get_1v1_cached(impassable, b.cfg.hq_locks_pieces, rel);
        raw_v = tb->val[((pos_arr[0][0] * 60 + pos_arr[1][0]) << 1) | turn_c];
    } else {
        int atk_c = (cnt[0] == 2) ? 0 : 1;
        int def_c = 1 - atk_c;
        int p1 = pos_arr[atk_c][0], p2 = pos_arr[atk_c][1];
        Rank r1 = rk_arr[atk_c][0], r2 = rk_arr[atk_c][1];
        if (static_cast<int>(r1) < static_cast<int>(r2)) {
            std::swap(p1, p2);
            std::swap(r1, r2);
        }
        int pd = pos_arr[def_c][0];
        Rank rd = rk_arr[def_c][0];
        int rel1 = cmp_rank_rel(r1, rd);
        int rel2 = cmp_rank_rel(r2, rd);
        int tb_turn = (turn_c == atk_c) ? 0 : 1;
        auto tb = get_2v1_cached(impassable, b.cfg.hq_locks_pieces, rel1, rel2);
        raw_v = tb->lookup(p1, p2, pd, tb_turn);
    }

    int outcome = (raw_v > 0) ? 1 : ((raw_v < 0) ? -1 : 0);
    int dtm = (raw_v > 0) ? (raw_v - 1) : ((raw_v < 0) ? (-raw_v - 1) : 0);

    // 70 步无吃子判和时钟边界校验：若距离终局捕获超过剩余无吃子步数，则不可直接按必胜裁定
    if (outcome != 0 && b.cfg.no_capture_draw_plies > 0) {
        if (b.quiet + dtm > b.cfg.no_capture_draw_plies) {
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
    // Syzygy 准则：仅在精确必胜/必败 (outcome != 0) 时截断搜索返回 ±(WIN_SCORE-(ply+dtm))；
    // 理论和棋态 (outcome == 0) 交由静态专家评估区分物质/围营施压梯度，杜绝优势方弃子或放弃逼营。
    if (outcome == 0) {
        return false;
    }
    if (out_score != nullptr) *out_score = sc;
    return true;
}

EndgameTBProbeResult probe_endgame_tb_blob(const std::string& blob) {
    JunqiBoard b = board_from_blob(blob);
    EndgameTBProbeResult res{};
    probe_endgame_tb(b, &res.score, &res);
    return res;
}

}  // namespace junqi
