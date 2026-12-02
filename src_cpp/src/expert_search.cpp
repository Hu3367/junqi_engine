#include "expert_search.h"

#include "endgame_tb.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <thread>

namespace junqi {

namespace {
constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
constexpr double SHARED_TT_SCALE = 524288.0;          // 2^19 定点精度 (~1.9e-6)
constexpr double SHARED_TT_INV_SCALE = 1.0 / 524288.0;
constexpr double SHARED_TT_MAX_ABS = 1005000.0;

inline uint64_t pack_shared_tt_data(int depth, double score, int flag,
                                    bool has_move, const Action& mv) {
    double clamped = std::max(-SHARED_TT_MAX_ABS, std::min(SHARED_TT_MAX_ABS, score));
    int64_t q = static_cast<int64_t>(std::llround(clamped * SHARED_TT_SCALE));
    uint64_t uq = static_cast<uint64_t>(q) & ((1ULL << 41) - 1ULL);
    uint64_t d_clamped = static_cast<uint64_t>(std::max(0, std::min(63, depth)));
    uint64_t f_bits = static_cast<uint64_t>(flag & 0x3);
    uint64_t hm_bit = has_move ? 1ULL : 0ULL;
    uint64_t mk_bit = (mv.kind == ActionKind::MOVE) ? 1ULL : 0ULL;
    uint64_t frm_bits = static_cast<uint64_t>(mv.frm & 0x3F);
    uint64_t to_bits = static_cast<uint64_t>(mv.to & 0x3F);

    return 1ULL | (f_bits << 1) | (d_clamped << 3) | (hm_bit << 9) |
           (mk_bit << 10) | (frm_bits << 11) | (to_bits << 17) | (uq << 23);
}

inline void unpack_shared_tt_data(uint64_t d, int* out_depth, double* out_score,
                                  int* out_flag, bool* out_has_move, Action* out_mv) {
    *out_flag = static_cast<int>((d >> 1) & 0x3ULL);
    *out_depth = static_cast<int>((d >> 3) & 0x3FULL);
    *out_has_move = ((d >> 9) & 1ULL) != 0ULL;
    ActionKind k = (((d >> 10) & 1ULL) != 0ULL) ? ActionKind::MOVE : ActionKind::FLIP;
    uint8_t frm = static_cast<uint8_t>((d >> 11) & 0x3FULL);
    uint8_t to = static_cast<uint8_t>((d >> 17) & 0x3FULL);
    *out_mv = (k == ActionKind::MOVE) ? Action::make_move(frm, to) : Action::make_flip(frm);

    uint64_t uq = d >> 23;
    if ((uq & (1ULL << 40)) != 0ULL) {
        uq |= (~0ULL << 41);
    }
    int64_t q = static_cast<int64_t>(uq);
    *out_score = static_cast<double>(q) * SHARED_TT_INV_SCALE;
}

// 剩余暗子池：COMPOSITION − 明子 − 阵亡（按 Python Counter 的插入序：
// 先 "r" 后 "b"，每个颜色内按 COMPOSITION 序 SI..QI）
void remaining_types(const JunqiBoard& b, int rem[2][12], int* total) {
    int rev[2][12] = {};
    int dead[2][12] = {};
    for (int i = 0; i < NUM_CELLS; ++i) {
        const Piece& p = b.cells[i];
        if (p.is_empty() || !p.revealed) continue;
        int k = rank_kind(static_cast<uint8_t>(p.rank));
        if (k >= 0) rev[(p.color == Color::RED) ? 0 : 1][k]++;
    }
    for (const Piece& p : b.dead) {
        int k = rank_kind(static_cast<uint8_t>(p.rank));
        if (k >= 0) dead[(p.color == Color::RED) ? 0 : 1][k]++;
    }
    int t = 0;
    for (int c = 0; c < 2; ++c) {
        for (int k = 0; k < 12; ++k) {
            int v = RANK_COMP[k] - rev[c][k] - dead[c][k];
            rem[c][k] = v > 0 ? v : 0;
            t += rem[c][k];
        }
    }
    *total = t;
}

bool can_direct_attack_sq(const JunqiBoard& b, int src, int dst) {
    if (src == dst || src < 0 || src >= NUM_CELLS || dst < 0 || dst >= NUM_CELLS) return false;
    const auto& nb_tab = get_expert_road_neighbors()[src];
    for (int k = 0; k < nb_tab.count; ++k) {
        if (nb_tab.neighbors[k] == dst) return true;
    }
    if (is_rail_idx(src) && is_rail_idx(dst)) {
        int r0 = src / 5, c0 = src % 5;
        int rt = dst / 5, ct = dst % 5;
        if (r0 == rt) {
            int dc = (ct > c0) ? 1 : -1;
            for (int c = c0 + dc; c >= 0 && c < 5; c += dc) {
                int nxt = r0 * 5 + c;
                if (!is_rail_idx(nxt)) break;
                if (nxt == dst) return true;
                if (!b.cells[nxt].is_empty()) break;
            }
        } else if (c0 == ct) {
            int dr = (rt > r0) ? 1 : -1;
            int cr = r0;
            for (int r = r0 + dr; r >= 0 && r < 12; r += dr) {
                if (((cr == 5 && r == 6) || (cr == 6 && r == 5)) && (c0 == 1 || c0 == 3)) break;
                int nxt = r * 5 + c0;
                if (!is_rail_idx(nxt)) break;
                if (nxt == dst) return true;
                if (!b.cells[nxt].is_empty()) break;
                cr = r;
            }
        }
    }
    return false;
}

bool is_strict_chase_cpp(const JunqiBoard& b_before, const Action& act, const JunqiBoard& b_after) {
    if (act.kind != ActionKind::MOVE || !b_before.cells[act.to].is_empty()) return false;
    const Piece& mover = b_before.cells[act.frm];
    if (mover.is_empty() || !mover.revealed) return false;
    uint8_t mr = static_cast<uint8_t>(mover.rank);
    if (mr < 5 || mr > 13) return false;
    if (!is_camp_idx(act.frm)) {
        for (int ep = 0; ep < NUM_CELLS; ++ep) {
            if (ep == act.frm) continue;
            const Piece& epc = b_before.cells[ep];
            if (epc.is_empty() || !epc.revealed || epc.color == mover.color) continue;
            uint8_t er = static_cast<uint8_t>(epc.rank);
            if (er == 21 || er == 22) continue;
            if ((er == 20 || er >= mr) && can_direct_attack_sq(b_before, ep, act.frm)) {
                return false;
            }
        }
    }
    for (int tp = 0; tp < NUM_CELLS; ++tp) {
        if (is_camp_idx(tp)) continue;
        const Piece& tpc = b_after.cells[tp];
        if (tpc.is_empty() || !tpc.revealed || tpc.color == mover.color) continue;
        uint8_t tr = static_cast<uint8_t>(tpc.rank);
        if (tr < 5 || tr > 13) continue;
        if (mr > tr && can_direct_attack_sq(b_after, act.to, tp) &&
            !can_direct_attack_sq(b_before, act.frm, tp)) {
            return true;
        }
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------- 基础设施

void ExpertSearch::clear_heuristics() {
    killers_.fill({});
    killer_n_.fill(0);
    history_.fill(0);
    countermoves_.fill({});
    has_cm_.fill(false);
    prev_move_stack_.fill({});
    has_prev_stack_.fill(false);
}

void ExpertSearch::clear_tt() {
    if (tt_.empty()) {
        tt_.resize(1u << 18);
        tt_mask_ = tt_.size() - 1;
    }
    for (auto& e : tt_) e.used = false;
    if (!shared_tt_.slots.empty()) {
        shared_tt_.clear();
    }
    null_cache_valid_ = false;
}

void ExpertSearch::set_deadline_ms(double ms) {
    if (ms > 0.0) {
        has_deadline_ = true;
        deadline_ = std::chrono::steady_clock::now().time_since_epoch() +
                    std::chrono::duration<double>(ms / 1000.0);
    } else {
        has_deadline_ = false;
    }
}

bool ExpertSearch::check_path_repetition(uint64_t key, int cur_turn, int cur_ply, double* out_score) const {
    for (int idx = static_cast<int>(path_.size()) - 1; idx >= 0; --idx) {
        if (path_[idx].key == key) {
            if (perpetual_chase_loss && (static_cast<int>(path_.size()) - idx) >= 4) {
                bool chase0 = true, chase1 = true;
                int cnt0 = 0, cnt1 = 0;
                for (size_t k = static_cast<size_t>(idx); k < path_.size(); ++k) {
                    if (path_[k].seat == 0) {
                        cnt0++;
                        if (!path_[k].is_chase) chase0 = false;
                    } else {
                        cnt1++;
                        if (!path_[k].is_chase) chase1 = false;
                    }
                }
                const bool u0 = (cnt0 > 0 && chase0) && !(cnt1 > 0 && chase1);
                const bool u1 = (cnt1 > 0 && chase1) && !(cnt0 > 0 && chase0);
                if (u0) {
                    const double win = EXPERT_WIN_SCORE - cur_ply;
                    *out_score = (cur_turn == 1) ? win : -win;
                    return true;
                }
                if (u1) {
                    const double win = EXPERT_WIN_SCORE - cur_ply;
                    *out_score = (cur_turn == 0) ? win : -win;
                    return true;
                }
            }
            *out_score = 0.0;
            return true;
        }
    }
    return false;
}

void ExpertSearch::tt_store(uint64_t key, int depth, double score, int flag,
                            const Action& mv) {
    if (active_shared_tt_ != nullptr) {
        SharedTTSlot& slot = active_shared_tt_->slots[key & active_shared_tt_->mask];
        uint64_t old_xk = slot.xor_key.load(std::memory_order_relaxed);
        uint64_t old_d = slot.data.load(std::memory_order_relaxed);
        if (old_d != 0ULL && (old_xk ^ old_d) == key) {
            int old_depth = static_cast<int>((old_d >> 3) & 0x3FULL);
            bool old_hm = ((old_d >> 9) & 1ULL) != 0ULL;
            if (depth < old_depth && old_hm) {
                return;
            }
            if (depth < old_depth && !old_hm) {
                int old_f = 0;
                double old_sc = 0.0;
                Action dummy_mv{};
                unpack_shared_tt_data(old_d, &old_depth, &old_sc, &old_f, &old_hm, &dummy_mv);
                uint64_t merged = pack_shared_tt_data(old_depth, old_sc, old_f, true, mv);
                slot.xor_key.store(key ^ merged, std::memory_order_relaxed);
                slot.data.store(merged, std::memory_order_relaxed);
                return;
            }
        }
        uint64_t nd = pack_shared_tt_data(depth, score, flag, true, mv);
        slot.xor_key.store(key ^ nd, std::memory_order_relaxed);
        slot.data.store(nd, std::memory_order_relaxed);
        return;
    }

    if (tt_.empty()) clear_tt();
    TTEntry& e = tt_[key & tt_mask_];
    if (!e.used || e.key != key || depth >= e.depth) {
        e.key = key;
        e.depth = depth;
        e.score = score;
        e.flag = flag;
        e.used = true;
        e.has_move = true;
        e.move = mv;
    } else if (!e.has_move) {
        e.has_move = true;
        e.move = mv;
    }
}

bool ExpertSearch::tt_lookup(uint64_t key, int depth, double alpha, double beta,
                             bool* has_move, Action* mv, double* out_cut) {
    if (active_shared_tt_ != nullptr) {
        const SharedTTSlot& slot = active_shared_tt_->slots[key & active_shared_tt_->mask];
        uint64_t xk = slot.xor_key.load(std::memory_order_relaxed);
        uint64_t d = slot.data.load(std::memory_order_relaxed);
        if (d == 0ULL || (xk ^ d) != key) return false;

        int e_depth = 0, e_flag = 0;
        double e_score = 0.0;
        bool e_hm = false;
        Action e_mv{};
        unpack_shared_tt_data(d, &e_depth, &e_score, &e_flag, &e_hm, &e_mv);
        if (e_hm) {
            *has_move = true;
            *mv = e_mv;
        }
        if (e_depth >= depth) {
            stats.tt_hits++;
            if (e_flag == TT_FLAG_EXACT ||
                (e_flag == TT_FLAG_LOWER_BOUND && e_score >= beta) ||
                (e_flag == TT_FLAG_UPPER_BOUND && e_score <= alpha)) {
                *out_cut = e_score;
                return true;
            }
        }
        return false;
    }

    if (tt_.empty()) clear_tt();
    const TTEntry& e = tt_[key & tt_mask_];
    if (!e.used || e.key != key) return false;
    if (e.has_move) {
        *has_move = true;
        *mv = e.move;
    }
    if (e.depth >= depth) {
        stats.tt_hits++;
        if (e.flag == TT_FLAG_EXACT ||
            (e.flag == TT_FLAG_LOWER_BOUND && e.score >= beta) ||
            (e.flag == TT_FLAG_UPPER_BOUND && e.score <= alpha)) {
            *out_cut = e.score;
            return true;
        }
    }
    return false;
}

void ExpertSearch::update_cutoff_heuristics(const Action& a, int ply_depth, int depth) {
    if (ply_depth >= MAX_SEARCH_DEPTH) return;
    bool exists = false;
    for (int i = 0; i < killer_n_[ply_depth]; ++i) {
        if (killers_[ply_depth][i].kind == a.kind && killers_[ply_depth][i].frm == a.frm &&
            (a.kind != ActionKind::MOVE || killers_[ply_depth][i].to == a.to)) {
            exists = true;
            break;
        }
    }
    if (!exists) {
        // insert(0) + pop 到 MAX_KILLERS
        for (int i = MAX_KILLERS - 1; i > 0; --i) killers_[ply_depth][i] = killers_[ply_depth][i - 1];
        killers_[ply_depth][0] = a;
        if (killer_n_[ply_depth] < MAX_KILLERS) killer_n_[ply_depth]++;
    }
    size_t hk = static_cast<size_t>(a.frm) * NUM_CELLS + a.to;
    int v = history_[hk] + depth * depth;
    history_[hk] = v > MAX_HISTORY ? MAX_HISTORY : v;
    if (use_lmr && ply_depth > 0 && ply_depth - 1 < MAX_SEARCH_DEPTH && has_prev_stack_[ply_depth - 1]) {
        const Action& pm = prev_move_stack_[ply_depth - 1];
        if (pm.kind == ActionKind::MOVE) {
            size_t cm_idx = static_cast<size_t>(pm.frm) * NUM_CELLS + pm.to;
            countermoves_[cm_idx] = a;
            has_cm_[cm_idx] = true;
        }
    }
}

double ExpertSearch::_killer_history_bonus(const Action& act) const {
    if (cur_ply_depth_ < MAX_SEARCH_DEPTH) {
        for (int i = 0; i < killer_n_[cur_ply_depth_]; ++i) {
            const Action& k = killers_[cur_ply_depth_][i];
            if (k.kind == act.kind && k.frm == act.frm &&
                (act.kind != ActionKind::MOVE || k.to == act.to)) {
                return 50'000.0;
            }
        }
    }
    if (use_lmr && act.kind == ActionKind::MOVE && cur_ply_depth_ > 0 &&
        cur_ply_depth_ - 1 < MAX_SEARCH_DEPTH && has_prev_stack_[cur_ply_depth_ - 1]) {
        const Action& pm = prev_move_stack_[cur_ply_depth_ - 1];
        if (pm.kind == ActionKind::MOVE) {
            size_t cm_idx = static_cast<size_t>(pm.frm) * NUM_CELLS + pm.to;
            if (has_cm_[cm_idx] && countermoves_[cm_idx].kind == ActionKind::MOVE &&
                countermoves_[cm_idx].frm == act.frm && countermoves_[cm_idx].to == act.to) {
                return 42'000.0;
            }
        }
    }
    if (act.kind == ActionKind::MOVE) {
        int h = history_[static_cast<size_t>(act.frm) * NUM_CELLS + act.to];
        if (h > 0) return 10'000.0 + static_cast<double>(h < MAX_HISTORY ? h : MAX_HISTORY);
    }
    return 0.0;
}

// ---------------------------------------------------------------- 走法排序

std::vector<Action> ExpertSearch::order_actions(const JunqiBoard& b,
                                                std::vector<Action>& acts,
                                                const OrderCtx& ctx) {
    if (acts.size() <= 1) return acts;
    cur_has_tt_ = ctx.has_tt_move;
    cur_tt_ = ctx.tt_move;
    cur_ply_depth_ = ctx.ply_depth;

    struct ScoredAct {
        Action a;
        double sc;
    };
    std::vector<ScoredAct> moves, flips;
    moves.reserve(acts.size());
    flips.reserve(acts.size());
    for (const Action& a : acts) {
        double sc = _score_action(b, a);
        if (a.kind == ActionKind::MOVE) moves.push_back(ScoredAct{a, sc});
        else flips.push_back(ScoredAct{a, sc});
    }

    if (flips.size() > 5) {
        std::stable_sort(flips.begin(), flips.end(),
                         [](const ScoredAct& x, const ScoredAct& y) {
                             return x.sc > y.sc;
                         });
        size_t mf = moves.empty() ? 8 : ((use_lmr && ctx.ply_depth >= 2) ? 2 : 3);
        if (flips.size() > mf) flips.resize(mf);
    }

    std::vector<ScoredAct> merged;
    merged.reserve(moves.size() + flips.size());
    merged.insert(merged.end(), moves.begin(), moves.end());
    merged.insert(merged.end(), flips.begin(), flips.end());
    std::stable_sort(merged.begin(), merged.end(),
                     [](const ScoredAct& x, const ScoredAct& y) {
                         return x.sc > y.sc;
                     });
    std::vector<Action> out;
    out.reserve(merged.size());
    for (const auto& item : merged) out.push_back(item.a);
    cur_has_tt_ = false;
    return out;
}

// ---------------------------------------------------------------- 机会节点

double ExpertSearch::chance_flip_(JunqiBoard& b, uint8_t pos, int depth, int ply_depth,
                                  double alpha, double beta) {
    stats.chance_nodes++;

    int rem[2][12];
    int total_hidden = 0;
    remaining_types(b, rem, &total_hidden);

    if (total_hidden <= 0) {
        JunqiBoard child = b;
        apply_expert(child, Action::make_flip(pos));
        return -negamax_(child, depth - 1, ply_depth + 1, -beta, -alpha);
    }

    // 构造"翻开为 (color, rank)"的子局面（与 Python 完全一致：
    // **不走 apply**，只做首翻定色 + ply/quiet+1 + 困毙检查）
    auto make_child = [&](int c, int k) {
        JunqiBoard child = b;
        Color clr = (c == 0) ? Color::RED : Color::BLUE;
        child.cells[pos] = Piece{static_cast<Rank>(RANK_VALS[k]), clr, true};
        if (!child.first_flip_done) {
            child.seat_color[child.turn] = clr;
            child.seat_color[1 - child.turn] = other_color(clr);
            child.first_flip_done = true;
        }
        child.turn = 1 - child.turn;
        child.ply = b.ply + 1;
        child.quiet = b.quiet + 1;
        if (child.remaining_hidden_count() == 0 && !has_any_move(child)) {
            child.winner = static_cast<int>(b.turn);
            child.win_reason = "immobilized";
        }
        return child;
    };

    // 战术交火区检测与几率前沿受限展开判断 (P1.A 增强)
    bool in_tactical = false;
    const auto& rn = get_road_neighbors()[pos];
    for (uint8_t i = 0; i < rn.count; ++i) {
        uint8_t np = rn.neighbors[i];
        if (is_camp_idx(np)) {
            in_tactical = true;
            break;
        }
        const Piece& pc = b.cells[np];
        if (!pc.is_empty() && pc.revealed && pc.rank != Rank::LEI && pc.rank != Rank::QI) {
            in_tactical = true;
            break;
        }
    }

    const int flip_qdepth = std::min(
        (ply_depth >= 2 || (ply_depth >= 1 && depth <= 1)) ? 1 : 2,
        qsearch_depth);
    bool rail_attack_link = false;
    if (is_rail_idx(static_cast<uint8_t>(pos))) {
        static const int drs[4] = {-1, 1, 0, 0};
        static const int dcs[4] = {0, 0, 1, -1};
        int r0 = pos / COLS, c0 = pos % COLS;
        for (int d = 0; d < 4; ++d) {
            int cr = r0, cc = c0;
            while (true) {
                int nr = cr + drs[d], nc = cc + dcs[d];
                if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS) break;
                int nxt = nr * COLS + nc;
                if (!is_rail_idx(static_cast<uint8_t>(nxt))) break;
                if (is_cross_blocked(static_cast<uint8_t>(cr * COLS + cc),
                                     static_cast<uint8_t>(nxt))) break;
                if (!b.cells[nxt].is_empty()) {
                    if (b.cells[nxt].revealed) rail_attack_link = true;
                    break;
                }
                cr = nr;
                cc = nc;
            }
        }
    }

    const bool local_needs_qs = (!b.first_flip_done) || in_tactical || rail_attack_link;
    double ambient_qdelta = 0.0;
    double quiet_1ply_delta = 0.0;
    const bool need_ply2_quiet = (ply_depth == 1 && depth >= 2);
    if (b.first_flip_done && (flip_qdepth > 0 || need_ply2_quiet)) {
        uint64_t b_zkey = b.compute_zobrist();
        if (null_cache_valid_ && null_cache_key_ == b_zkey &&
            null_cache_ply_ == b.ply && null_cache_quiet_ == b.quiet &&
            null_cache_fqd_ == flip_qdepth && null_cache_need_q_ == need_ply2_quiet) {
            ambient_qdelta = null_cache_ambient_;
            quiet_1ply_delta = null_cache_quiet_d_;
        } else {
            JunqiBoard null_b = b;
            null_b.turn = 1 - null_b.turn;
            null_b.ply = b.ply + 1;
            null_b.quiet = b.quiet + 1;
            double base_opp = eval_expert_board(null_b, static_cast<int>(null_b.turn), w, false);
            if (flip_qdepth > 0) {
                double qs_opp = _qsearch(null_b, -EXPERT_WIN_SCORE, EXPERT_WIN_SCORE, flip_qdepth);
                if (qs_opp > base_opp) ambient_qdelta = qs_opp - base_opp;
            }
            if (need_ply2_quiet) {
                int sub_qd = (flip_qdepth > 1) ? (flip_qdepth - 1) : 1;
                std::vector<Action> n_acts = null_b.legal_actions();
                Color null_my = null_b.my_color();
                Color null_opp = other_color(null_my);
                double best_qm = base_opp;
                for (const Action& na : n_acts) {
                    if (na.kind != ActionKind::MOVE) continue;
                    if (!null_b.cells[na.to].is_empty()) continue;
                    if (is_camp_idx(na.frm) && is_camp_idx(na.to)) continue;
                    const Piece& mv = null_b.cells[na.frm];
                    bool keep = is_camp_idx(na.to);
                    if (!keep && !is_camp_idx(na.frm) &&
                        (static_cast<int>(mv.rank) >= static_cast<int>(Rank::SHI) ||
                         mv.rank == Rank::ZHA)) {
                        const CellNeighbors& tnb = get_road_neighbors()[na.to];
                        for (int k = 0; k < tnb.count; ++k) {
                            uint8_t c2 = tnb.neighbors[k];
                            if (is_camp_idx(c2) && null_b.cells[c2].is_empty()) {
                                keep = true;
                                break;
                            }
                        }
                    }
                    if (!keep && mv.rank == Rank::GONG && null_opp != Color::NONE) {
                        const CellNeighbors& tnb = get_road_neighbors()[na.to];
                        for (int k = 0; k < tnb.count; ++k) {
                            const Piece& ep = null_b.cells[tnb.neighbors[k]];
                            if (!ep.is_empty() && ep.revealed && ep.color == null_opp &&
                                (ep.rank == Rank::LEI || ep.rank == Rank::QI)) {
                                keep = true;
                                break;
                            }
                        }
                    }
                    if (!keep && is_camp_idx(na.frm) && null_my != Color::NONE) {
                        const CellNeighbors& fnb = get_road_neighbors()[na.frm];
                        for (int k = 0; k < fnb.count; ++k) {
                            const Piece& fp = null_b.cells[fnb.neighbors[k]];
                            if (!fp.is_empty() && fp.revealed && fp.color == null_my &&
                                (fp.rank == Rank::SI || fp.rank == Rank::JUN)) {
                                keep = true;
                                break;
                            }
                        }
                    }
                    if (!keep) continue;
                    JunqiBoard qchild = null_b;
                    apply_expert(qchild, na);
                    double qv = -_qsearch(qchild, -EXPERT_WIN_SCORE, -best_qm, sub_qd);
                    if (qv > best_qm) best_qm = qv;
                }
                if (best_qm > base_opp) quiet_1ply_delta = best_qm - base_opp;
            }
            null_cache_valid_ = true;
            null_cache_key_ = b_zkey;
            null_cache_ply_ = b.ply;
            null_cache_quiet_ = b.quiet;
            null_cache_fqd_ = flip_qdepth;
            null_cache_need_q_ = need_ply2_quiet;
            null_cache_ambient_ = ambient_qdelta;
            null_cache_quiet_d_ = quiet_1ply_delta;
        }
    }

    auto child_value_win = [&](JunqiBoard& child, double qa, double qb) -> double {
        if (child.is_terminal()) {
            if (child.winner == -1) return 0.0;
            double win = EXPERT_WIN_SCORE - child.ply;
            return (child.winner == static_cast<int>(child.turn)) ? win : -win;
        }
        if (flip_qdepth > 0) {
            if (local_needs_qs) {
                double q_val = _qsearch(child, qa, qb, flip_qdepth);
                if (quiet_1ply_delta > 0.0) {
                    double s_val = eval_expert_board(child, static_cast<int>(child.turn), w, false);
                    return std::max(q_val, s_val + quiet_1ply_delta);
                }
                return q_val;
            }
            double s_val = eval_expert_board(child, static_cast<int>(child.turn), w, false);
            double best_d = std::max(ambient_qdelta, quiet_1ply_delta);
            if (s_val + best_d >= EXPERT_WIN_SCORE * 0.5) {
                return _qsearch(child, qa, qb, flip_qdepth);
            }
            return s_val + best_d;
        }
        return eval_expert_board(child, static_cast<int>(child.turn), w, false);
    };
    auto child_value = [&](JunqiBoard& child) -> double {
        return child_value_win(child, -EXPERT_WIN_SCORE, EXPERT_WIN_SCORE);
    };

    bool allow_restricted_star1 = (ply_depth == 1 && depth >= 3 && in_tactical);

    double max_pv = 0.0;
    for (double v : w.piece) max_pv = std::max(max_pv, v);
    if (max_pv <= 0.0) max_pv = 135.0;
    const double v_bound = (total_hidden <= 6)
                               ? static_cast<double>(EXPERT_WIN_SCORE)
                               : std::max(600.0, max_pv * 8.0);
    double v_max = v_bound;
    double v_min = -v_bound;

    // 几率前沿截断：深层直接求解析期望，杜绝 (24)^d 组合爆炸；
    // 限时模式 (use_lmr) 下按概率降序遍历并接入严格 Ballard Star1 边界截断与窄窗 QSearch，大幅削减无效 qnodes。
    if ((depth <= 1 || ply_depth >= 1) && !allow_restricted_star1) {
        if (!use_lmr) {
            double expected = 0.0;
            for (int c = 0; c < 2; ++c) {
                for (int k = 0; k < 12; ++k) {
                    int cnt = rem[c][k];
                    if (cnt <= 0) continue;
                    double prob = static_cast<double>(cnt) / total_hidden;
                    JunqiBoard child = make_child(c, k);
                    expected += prob * (-child_value(child));
                }
            }
            return expected;
        }
        std::array<std::array<int, 3>, 24> fast_outs{};
        int n_outs = 0;
        for (int c = 0; c < 2; ++c) {
            for (int k = 0; k < 12; ++k) {
                if (rem[c][k] > 0) fast_outs[n_outs++] = {c, k, rem[c][k]};
            }
        }
        std::stable_sort(fast_outs.begin(), fast_outs.begin() + n_outs,
                         [](const std::array<int, 3>& a, const std::array<int, 3>& b) {
                             return a[2] > b[2];
                         });
        const double win_sc = static_cast<double>(EXPERT_WIN_SCORE);
        double v_fast = win_sc;
        if (total_hidden >= 7) {
            v_fast = std::max(650.0, max_pv * 6.5);
        } else if (b.first_flip_done && total_hidden >= 3 &&
                   std::abs(alpha) < win_sc * 0.5 && std::abs(beta) < win_sc * 0.5) {
            int my_mob = 0, opp_mob = 0;
            bool flag_risk = false;
            const Color my_c = b.my_color();
            const Color opp_c = other_color(my_c);
            for (int sq = 0; sq < NUM_CELLS; ++sq) {
                const Piece& p = b.cells[sq];
                if (p.is_empty() || !p.revealed) continue;
                if (p.rank == Rank::QI) {
                    const auto& fnb = get_road_neighbors()[sq];
                    const Color atk_c = (p.color == my_c) ? opp_c : my_c;
                    for (uint8_t k = 0; k < fnb.count; ++k) {
                        const Piece& ap = b.cells[fnb.neighbors[k]];
                        if (!ap.is_empty() && ap.revealed && ap.color == atk_c &&
                            ap.rank != Rank::LEI && ap.rank != Rank::QI) {
                            flag_risk = true;
                            break;
                        }
                    }
                } else if (p.rank != Rank::LEI) {
                    if (p.color == my_c) my_mob++;
                    else opp_mob++;
                }
            }
            if (!flag_risk && my_mob >= 2 && opp_mob >= 2) {
                v_fast = std::max(720.0, max_pv * 6.5);
            }
        }
        double v_lo = -v_fast;
        double v_hi = v_fast;
        double expected = 0.0;
        double rem_p = 1.0;
        for (int oi = 0; oi < n_outs; ++oi) {
            if ((oi & 3) == 0 && is_stopped()) return alpha;
            const auto& o = fast_outs[oi];
            const double prob = static_cast<double>(o[2]) / total_hidden;
            if (expected + rem_p * v_hi <= alpha) {
                stats.star1_cutoffs++;
                return alpha;
            }
            if (expected + rem_p * v_lo >= beta) {
                stats.star1_cutoffs++;
                return beta;
            }
            const double rem_after = rem_p - prob;
            const double va = std::max(v_lo, (alpha - expected - rem_after * v_hi) / prob);
            const double vb = std::min(v_hi, (beta - expected - rem_after * v_lo) / prob);
            double qa = std::max(-win_sc, -vb - 1e-3);
            double qb = std::min(win_sc, -va + 1e-3);
            if (qa >= qb) {
                qa = -win_sc;
                qb = win_sc;
            }
            JunqiBoard child = make_child(o[0], o[1]);
            double v = -child_value_win(child, qa, qb);
            if (v_lo > -win_sc && (v < v_lo || v > v_hi)) {
                v_lo = -win_sc;
                v_hi = win_sc;
                if (std::abs(v) < win_sc * 0.5) {
                    v = -child_value_win(child, -win_sc, win_sc);
                }
            }
            expected += prob * v;
            rem_p = rem_after;
        }
        return expected;
    }

    // Star1：按概率降序（稳定），配 Star1 边界剪枝
    std::vector<std::array<int, 3>> outcomes;   // {color, kind, count}
    for (int c = 0; c < 2; ++c) {
        for (int k = 0; k < 12; ++k) {
            if (rem[c][k] > 0) outcomes.push_back({c, k, rem[c][k]});
        }
    }
    std::stable_sort(outcomes.begin(), outcomes.end(),
                     [](const std::array<int, 3>& a, const std::array<int, 3>& b) {
                         return a[2] > b[2];
                     });

    double expected_value = 0.0;
    double remaining_prob = 1.0;

    constexpr size_t kRestrictedStar1Slots = 3;
    constexpr size_t kRootFullStar1Slots = 8;
    // 仅在 depth == 3 时紧邻空行营的翻棋禁用分层（此时 d-2=1 会只算对手 ply-1 进营、漏算己方 ply-2 进营，
    // 产生 -6 分偶数层截断偏差；depth >= 4 时 d-2>=2 已同时覆盖双方进营回合，无单边偏差）
    bool has_adj_empty_camp = false;
    for (uint8_t i = 0; i < rn.count; ++i) {
        uint8_t np = rn.neighbors[i];
        if (is_camp_idx(np) && b.cells[np].is_empty()) {
            has_adj_empty_camp = true;
            break;
        }
    }
    const bool stratify_root_star1 =
        (!allow_restricted_star1 && ply_depth == 0 && depth >= 3 &&
         !(depth == 3 && has_adj_empty_camp) && outcomes.size() > kRootFullStar1Slots);
    int sub_depth = allow_restricted_star1 ? (depth - 2) : (depth - 1);

    // 受限展开 / 根层分层展开的**搜索子集**：按"战术重要性 → 出现概率 → color → 规范序"排序。
    // 累加顺序与 Star1 剪枝时机保持不变，只影响各身份的递归深度：
    //   - allow_restricted_star1 (ply==1, d>=3): Top-3 搜 d-2，长尾走 child_value；
    //   - stratify_root_star1    (ply==0, d>=3, >8项): Top-8 关键主力/炸弹全深 d-1，长尾小子搜 d-2（保留完整 1-ply 战术应对+QS）。
    // ⚠ 排序键必须与 Python `_evaluate_chance_flip` 的 ranking key 逐项一致。
    std::vector<char> do_search(outcomes.size(), 1);
    std::vector<int> outcome_depth(outcomes.size(), sub_depth);
    if (allow_restricted_star1 || stratify_root_star1) {
        std::vector<size_t> ranked(outcomes.size());
        for (size_t i = 0; i < ranked.size(); ++i) ranked[i] = i;
        std::sort(ranked.begin(), ranked.end(), [&](size_t x, size_t y) {
            const auto& ox = outcomes[x];
            const auto& oy = outcomes[y];
            if (STAR1_IMPORTANCE[ox[1]] != STAR1_IMPORTANCE[oy[1]]) {
                return STAR1_IMPORTANCE[ox[1]] > STAR1_IMPORTANCE[oy[1]];
            }
            if (ox[2] != oy[2]) return ox[2] > oy[2];
            if (ox[0] != oy[0]) return ox[0] < oy[0];
            return ox[1] < oy[1];
        });
        if (allow_restricted_star1) {
            std::fill(do_search.begin(), do_search.end(), 0);
            for (size_t j = 0; j < ranked.size() && j < kRestrictedStar1Slots; ++j) {
                do_search[ranked[j]] = 1;
            }
        } else {
            std::fill(outcome_depth.begin(), outcome_depth.end(), depth - 2);
            for (size_t j = 0; j < ranked.size() && j < kRootFullStar1Slots; ++j) {
                outcome_depth[ranked[j]] = depth - 1;
            }
        }
    }

    const double win_sc_s1 = static_cast<double>(EXPERT_WIN_SCORE);
    for (size_t i = 0; i < outcomes.size(); ++i) {
        if (is_stopped()) return alpha;
        const auto& o = outcomes[i];
        double prob = static_cast<double>(o[2]) / total_hidden;
        if (expected_value + remaining_prob * v_max <= alpha) {
            stats.star1_cutoffs++;
            return alpha;
        }
        if (expected_value + remaining_prob * v_min >= beta) {
            stats.star1_cutoffs++;
            return beta;
        }
        JunqiBoard child = make_child(o[0], o[1]);
        double v;
        if (do_search[i]) {
            if (use_lmr) {
                const double rem_after = remaining_prob - prob;
                const double v_a = std::max(v_min, (alpha - expected_value - rem_after * v_max) / prob);
                const double v_b = std::min(v_max, (beta - expected_value - rem_after * v_min) / prob);
                double w_a = std::max(-win_sc_s1, v_a - 1e-3);
                double w_b = std::min(win_sc_s1, v_b + 1e-3);
                if (w_a >= w_b) {
                    w_a = -win_sc_s1;
                    w_b = win_sc_s1;
                }
                v = -negamax_(child, outcome_depth[i], ply_depth + 1, -w_b, -w_a);
                if (!stopped && v_min > -win_sc_s1 && (v < v_min || v > v_max)) {
                    v_min = -win_sc_s1;
                    v_max = win_sc_s1;
                    if (std::abs(v) < win_sc_s1 * 0.5) {
                        v = -negamax_(child, outcome_depth[i], ply_depth + 1, -win_sc_s1, win_sc_s1);
                    }
                }
            } else {
                v = -negamax_(child, outcome_depth[i], ply_depth + 1, -EXPERT_WIN_SCORE, EXPERT_WIN_SCORE);
            }
        } else {
            // ⚠ 长尾必须取负：与上方解析期望分支 `prob * (-child_value(child))` 同一约定
            // （child_value 返回的是"翻出该身份后、对手视角"的值）。曾漏负号，
            // 导致受限展开分支的值整体偏移 2×长尾期望（实测差 30.66 分，
            // 与 Python 逐位比对 10/10 分歧）。
            v = -child_value(child);
        }
        expected_value += prob * v;
        remaining_prob -= prob;
    }
    return expected_value;
}

// ---------------------------------------------------------------- Negamax

double ExpertSearch::negamax_(JunqiBoard& b, int depth, int ply_depth,
                              double alpha, double beta) {
    stats.nodes++;

    if ((stats.nodes & 511) == 0) {
        if ((shared_stop_ != nullptr && shared_stop_->load(std::memory_order_relaxed)) ||
            (has_deadline_ && std::chrono::steady_clock::now().time_since_epoch() >= deadline_)) {
            stopped = true;
            if (shared_stop_ != nullptr) shared_stop_->store(true, std::memory_order_relaxed);
            return alpha;
        }
    }

    if (b.is_terminal()) {
        if (b.winner == -1) return 0.0;
        double win = EXPERT_WIN_SCORE - b.ply;
        return (b.winner == static_cast<int>(b.turn)) ? win : -win;
    }

    if (depth <= 0) return _qsearch(b, alpha, beta, qsearch_depth);

    uint64_t zk = b.compute_zobrist();
    double rep_sc = 0.0;
    if (check_path_repetition(zk, static_cast<int>(b.turn), b.ply, &rep_sc)) {
        return rep_sc;
    }

    double tb_score = 0.0;
    if (probe_endgame_tb(b, &tb_score)) {
        return tb_score;
    }

    bool has_tt_move = false;
    Action tt_move{};
    double cut = 0.0;
    bool cut_ok = tt_lookup(zk, depth, alpha, beta, &has_tt_move, &tt_move, &cut);
    if (cut_ok && ply_depth > 0) return cut;

    const double win_sc_nm = static_cast<double>(EXPERT_WIN_SCORE);
    const bool is_pv_node = (beta - alpha) > 0.1;
    const int rem_hid_node = b.remaining_hidden_count();
    bool has_static_ev = false;
    double static_ev = 0.0;
    bool flag_in_danger = false;
    if (use_lmr && ply_depth >= 1 && !is_pv_node && rem_hid_node >= 6 &&
        std::abs(alpha) < win_sc_nm * 0.5 && std::abs(beta) < win_sc_nm * 0.5 &&
        b.first_flip_done && (depth <= 2 || (!in_null_move_ && depth >= 4))) {
        const Color my_c = b.my_color();
        const Color opp_c = other_color(my_c);
        for (int sq = 0; sq < NUM_CELLS; ++sq) {
            const Piece& p = b.cells[sq];
            if (!p.is_empty() && p.revealed && p.rank == Rank::QI) {
                const auto& fnb = get_road_neighbors()[sq];
                const Color atk_c = (p.color == my_c) ? opp_c : my_c;
                for (uint8_t k = 0; k < fnb.count; ++k) {
                    const Piece& ap = b.cells[fnb.neighbors[k]];
                    if (!ap.is_empty() && ap.revealed && ap.color == atk_c &&
                        ap.rank != Rank::LEI && ap.rank != Rank::QI) {
                        flag_in_danger = true;
                        break;
                    }
                }
                if (flag_in_danger) break;
            }
        }
        if (!flag_in_danger) {
            static_ev = eval_expert_board(b, static_cast<int>(b.turn), w, false);
            has_static_ev = true;
            if (depth <= 2) {
                // 仅中盘（rem_hid>=6）启用静态空着剪枝 (RFP)，纯明/少暗子残局零损耗全搜防漏堡垒防守
                const double rfp_margin = (depth == 1) ? 185.0 : 315.0;
                if (static_ev - rfp_margin >= beta) {
                    return static_ev - rfp_margin;
                }
            } else if (!in_null_move_ && depth >= 4 && static_ev >= beta + 25.0) {
                // 安全空着剪枝 (Null-Move Pruning, R=2, depth>=4 & rem_hid>=6 确保子搜索至少 1 层静步+QS)
                JunqiBoard null_b = b;
                null_b.turn = 1 - b.turn;
                null_b.ply = b.ply + 1;
                null_b.quiet = b.quiet + 1;
                if (ply_depth < MAX_SEARCH_DEPTH) has_prev_stack_[ply_depth] = false;
                in_null_move_ = true;
                const double null_sc = -negamax_(null_b, depth - 3, ply_depth + 1, -beta, -beta + 0.05);
                in_null_move_ = false;
                if (stopped) return alpha;
                if (null_sc >= beta && null_sc < win_sc_nm * 0.5) {
                    return beta;
                }
            }
        }
    }

    std::vector<Action> acts = b.legal_actions();
    if (acts.empty()) return -(EXPERT_WIN_SCORE - b.ply);

    OrderCtx ctx;
    ctx.has_tt_move = has_tt_move;
    ctx.tt_move = tt_move;
    ctx.ply_depth = ply_depth;
    std::vector<Action> ordered = order_actions(b, acts, ctx);

    const bool skip_futile_flips =
        (has_static_ev && depth <= 2 && !flag_in_danger && rem_hid_node >= 6 &&
         (static_ev + (depth == 1 ? 115.0 : 185.0) <= alpha));

    double best_score = NEG_INF;
    Action best_act = ordered[0];
    int flag = TT_FLAG_UPPER_BOUND;

    for (size_t i = 0; i < ordered.size(); ++i) {
        if (stopped) break;
        const Action a = ordered[i];
        double score;
        if (a.kind == ActionKind::FLIP) {
            if (skip_futile_flips && best_score > -win_sc_nm * 0.5) {
                continue;
            }
            if (ply_depth < MAX_SEARCH_DEPTH) has_prev_stack_[ply_depth] = false;
            path_.push_back(PathStep{zk, static_cast<int>(b.turn), false});
            score = chance_flip_(b, a.frm, depth, ply_depth, alpha, beta);
            path_.pop_back();
        } else {
            const Piece& mover_pc = b.cells[a.frm];
            const Piece& dst_pc = b.cells[a.to];
            // 限时纯明残局关键战术延伸 (+1 ply)：工兵挖雷或纯明残局吃子/逼兑降维时，赋予子局面额外 1 层视野穿透入残局库/合围网
            const int tac_ext =
                (use_lmr && depth == 1 && ply_depth <= 4 && !dst_pc.is_empty() &&
                 (rem_hid_node == 0 || (mover_pc.rank == Rank::GONG && dst_pc.rank == Rank::LEI)))
                    ? 1
                    : 0;
            const int next_d = depth - 1 + tac_ext;
            bool is_cm_hit = false;
            bool is_killer_hit = false;
            if (use_lmr) {
                if (ply_depth < MAX_SEARCH_DEPTH) {
                    for (int ki = 0; ki < killer_n_[ply_depth]; ++ki) {
                        const Action& ka = killers_[ply_depth][ki];
                        if (ka.kind == ActionKind::MOVE && ka.frm == a.frm && ka.to == a.to) {
                            is_killer_hit = true;
                            break;
                        }
                    }
                }
                if (ply_depth > 0 && ply_depth - 1 < MAX_SEARCH_DEPTH && has_prev_stack_[ply_depth - 1]) {
                    const Action& pm = prev_move_stack_[ply_depth - 1];
                    if (pm.kind == ActionKind::MOVE) {
                        size_t cm_idx = static_cast<size_t>(pm.frm) * NUM_CELLS + pm.to;
                        is_cm_hit = (has_cm_[cm_idx] && countermoves_[cm_idx].kind == ActionKind::MOVE &&
                                     countermoves_[cm_idx].frm == a.frm && countermoves_[cm_idx].to == a.to);
                    }
                }
            }
            const int h_sc = history_[static_cast<size_t>(a.frm) * NUM_CELLS + a.to];
            const bool is_plain_quiet =
                dst_pc.is_empty() &&
                !is_camp_idx(a.frm) &&
                !is_camp_idx(a.to) &&
                !is_hq_idx(a.to) &&
                mover_pc.rank != Rank::GONG &&
                !is_cm_hit &&
                !is_killer_hit;
            // 仅中盘（rem_hid>=6）启用小子静步无效剪枝 (FP)，移除无条件 LMP 且残局零裁剪保护堡垒封堵着法
            const bool is_minor_fp_quiet =
                is_plain_quiet &&
                mover_pc.rank != Rank::ZHA &&
                static_cast<int>(mover_pc.rank) < static_cast<int>(Rank::SHI);
            if (use_lmr && has_static_ev && depth <= 2 && !flag_in_danger && rem_hid_node >= 6 &&
                is_minor_fp_quiet && i >= 3 && best_score > -win_sc_nm * 0.5) {
                const double fp_margin = (depth == 1) ? 135.0 : 235.0;
                if (static_ev + fp_margin <= alpha) {
                    continue;
                }
            }
            if (ply_depth < MAX_SEARCH_DEPTH) {
                prev_move_stack_[ply_depth] = a;
                has_prev_stack_[ply_depth] = true;
            }
            JunqiBoard child = b;
            apply_expert(child, a);
            const bool is_chase_step =
                perpetual_chase_loss && dst_pc.is_empty() && is_strict_chase_cpp(b, a, child);
            path_.push_back(PathStep{zk, static_cast<int>(b.turn), is_chase_step});
            if (i == 0) {
                score = -negamax_(child, next_d, ply_depth + 1, -beta, -alpha);
            } else {
                const bool is_major_brass =
                    (mover_pc.rank == Rank::SI || mover_pc.rank == Rank::JUN || mover_pc.rank == Rank::ZHA);
                const bool is_lmr_quiet = use_lmr && depth >= 3 && i >= 3 && is_plain_quiet && !is_major_brass;
                if (is_lmr_quiet) {
                    stats.lmr_reductions++;
                    int red = 1;
                    const bool is_minor_lmr = static_cast<int>(mover_pc.rank) < static_cast<int>(Rank::SHI);
                    if (is_minor_lmr && depth >= 4 && i >= 6 && h_sc == 0) red = 2;
                    if (is_minor_lmr && !is_pv_node && depth >= 5 && i >= 10 && h_sc == 0) red = 3;
                    const int red_d = std::max(1, next_d - red);
                    score = -negamax_(child, red_d, ply_depth + 1, -alpha - 0.05, -alpha);
                    if (score > alpha && !stopped) {
                        stats.lmr_researches++;
                        score = -negamax_(child, next_d, ply_depth + 1, -beta, -alpha);
                    }
                } else {
                    score = -negamax_(child, next_d, ply_depth + 1, -alpha - 0.05, -alpha);
                    if (alpha < score && score < beta && !stopped) {
                        stats.pvs_researches++;
                        score = -negamax_(child, next_d, ply_depth + 1, -beta, -alpha);
                    }
                }
            }
            path_.pop_back();
        }
        if (stopped) break;

        if (score > best_score) {
            best_score = score;
            best_act = a;
        }
        if (score > alpha) {
            alpha = score;
            flag = TT_FLAG_EXACT;
        }
        if (alpha >= beta) {
            flag = TT_FLAG_LOWER_BOUND;
            if (a.kind == ActionKind::MOVE) update_cutoff_heuristics(a, ply_depth, depth);
            break;
        }
    }

    if (!stopped) tt_store(zk, depth, best_score, flag, best_act);
    return best_score;
}

// ---------------------------------------------------------------- 顶层入口

void ExpertSearch::set_root_blob(const std::string& blob) {
    JunqiBoard b = board_from_blob(blob);
    root_board_snap_ = b;
    has_root_snap_ = true;
    base_path_.clear();
    base_path_.push_back(b.compute_zobrist());
}

void ExpertSearch::clear_root_path() {
    base_path_.clear();
    has_root_snap_ = false;
}

double ExpertSearch::negamax_blob(const std::string& blob, int depth, int ply_depth,
                                  double alpha, double beta) {
    in_null_move_ = false;
    JunqiBoard b = board_from_blob(blob);
    path_.clear();
    if (has_root_snap_ && !base_path_.empty() && ply_depth == 1) {
        bool root_chase = false;
        if (perpetual_chase_loss && b.ply == root_board_snap_.ply + 1 && b.quiet == root_board_snap_.quiet + 1) {
            int frm = -1, to = -1;
            for (int sq = 0; sq < NUM_CELLS; ++sq) {
                if (!root_board_snap_.cells[sq].is_empty() && b.cells[sq].is_empty()) frm = sq;
                else if (root_board_snap_.cells[sq].is_empty() && !b.cells[sq].is_empty()) to = sq;
            }
            if (frm >= 0 && to >= 0) {
                root_chase = is_strict_chase_cpp(
                    root_board_snap_,
                    Action::make_move(static_cast<uint8_t>(frm), static_cast<uint8_t>(to)),
                    b);
            }
        }
        path_.push_back(PathStep{base_path_[0], static_cast<int>(root_board_snap_.turn), root_chase});
    } else {
        for (uint64_t k : base_path_) {
            path_.push_back(PathStep{k, static_cast<int>(1 - b.turn), false});
        }
    }
    return negamax_(b, depth, ply_depth, alpha, beta);
}

double ExpertSearch::chance_flip_blob(const std::string& blob, int pos, int depth,
                                      int ply_depth, double alpha, double beta) {
    JunqiBoard b = board_from_blob(blob);
    path_.clear();
    for (uint64_t k : base_path_) {
        path_.push_back(PathStep{k, static_cast<int>(b.turn), false});
    }
    return chance_flip_(b, static_cast<uint8_t>(pos), depth, ply_depth, alpha, beta);
}

double ExpertSearch::eval_single_root_cand_(JunqiBoard& root_b, const RootCandSpec& spec,
                                            size_t cand_idx, int depth, bool use_window,
                                            double alpha_needed, bool* out_exact) {
    if (spec.is_terminal_move) {
        *out_exact = true;
        return spec.terminal_val;
    }
    const double win_sc = static_cast<double>(EXPERT_WIN_SCORE);
    if (spec.act.kind == ActionKind::MOVE) {
        JunqiBoard nxt = board_from_blob(spec.child_blob);
        const bool root_chase =
            perpetual_chase_loss && root_b.cells[spec.act.to].is_empty() &&
            is_strict_chase_cpp(root_b, spec.act, nxt);
        auto reset_root_path = [&]() {
            path_.clear();
            if (!base_path_.empty()) {
                path_.push_back(PathStep{base_path_[0], static_cast<int>(root_b.turn), root_chase});
            }
        };
        reset_root_path();
        prev_move_stack_[0] = spec.act;
        has_prev_stack_[0] = true;
        if (use_window && alpha_needed > -win_sc + 2.0) {
            const Rank root_mv_rk = root_b.cells[spec.act.frm].rank;
            const bool is_root_lmr =
                use_lmr &&
                depth >= 3 &&
                cand_idx >= 4 &&
                root_b.cells[spec.act.to].is_empty() &&
                !is_camp_idx(spec.act.frm) &&
                !is_camp_idx(spec.act.to) &&
                !is_hq_idx(spec.act.to) &&
                root_mv_rk != Rank::GONG &&
                root_mv_rk != Rank::SI &&
                root_mv_rk != Rank::JUN &&
                root_mv_rk != Rank::ZHA;
            double val;
            if (is_root_lmr) {
                stats.lmr_reductions++;
                const int root_red =
                    (depth >= 5 && cand_idx >= 9 && static_cast<int>(root_mv_rk) < static_cast<int>(Rank::SHI)) ? 2 : 1;
                const int root_rd = std::max(1, depth - 1 - root_red);
                val = -negamax_(nxt, root_rd, 1, -alpha_needed - 0.05, -alpha_needed);
                bool stp0 = stopped || (shared_stop_ != nullptr && shared_stop_->load(std::memory_order_relaxed));
                if (val > alpha_needed && !stp0) {
                    stats.lmr_researches++;
                    reset_root_path();
                    val = -negamax_(nxt, depth - 1, 1, -alpha_needed - 0.05, -alpha_needed);
                }
            } else {
                val = -negamax_(nxt, depth - 1, 1, -alpha_needed - 0.05, -alpha_needed);
            }
            *out_exact = false;
            bool is_stopped = stopped || (shared_stop_ != nullptr && shared_stop_->load(std::memory_order_relaxed));
            if (val > alpha_needed && !is_stopped) {
                reset_root_path();
                val = -negamax_(nxt, depth - 1, 1, -win_sc, -alpha_needed);
                *out_exact = true;
            }
            return val;
        }
        *out_exact = true;
        return -negamax_(nxt, depth - 1, 1, -win_sc, win_sc);
    } else {
        JunqiBoard b_copy = root_b;
        path_.clear();
        if (!base_path_.empty()) {
            path_.push_back(PathStep{base_path_[0], static_cast<int>(root_b.turn), false});
        }
        double val = chance_flip_(b_copy, spec.act.frm, depth, 0, alpha_needed, win_sc);
        *out_exact = (!use_window) || (val > alpha_needed);
        return val;
    }
}

std::vector<RootCandResult> ExpertSearch::search_root_parallel(
    const std::string& root_blob,
    const std::vector<RootCandSpec>& cands,
    int depth,
    double win_margin,
    bool exact_all,
    double corridor_margin,
    int num_threads) {
    const size_t n = cands.size();
    std::vector<RootCandResult> results(n);
    if (n == 0) return results;

    constexpr size_t MULTIPV_K = 6;
    const double win_sc = static_cast<double>(EXPERT_WIN_SCORE);
    auto compute_total = [&](double val, const RootCandSpec& sp) -> double {
        double soft_scale = (std::abs(val) >= win_sc * 0.5) ? 0.01 : 1.0;
        double bonus_part = sp.adj_offset + sp.r_pen;
        return (val - sp.r_pen) + soft_scale * bonus_part;
    };

    std::vector<double> top_exact_totals;
    top_exact_totals.reserve(MULTIPV_K + 1);
    auto record_exact_tot = [&](double tot) {
        auto it = std::lower_bound(top_exact_totals.begin(), top_exact_totals.end(), tot, std::greater<double>());
        top_exact_totals.insert(it, tot);
        if (top_exact_totals.size() > MULTIPV_K) {
            top_exact_totals.resize(MULTIPV_K);
        }
    };

    auto compute_alpha = [&](size_t idx, double cur_best_tot, double kth_exact_tot, bool has_kth,
                             const RootCandSpec& sp, bool* out_use_w) -> double {
        if (idx == 0 || cur_best_tot <= -win_sc * 0.5) {
            *out_use_w = false;
            return -win_sc;
        }
        if (exact_all) {
            // MultiPV-6 + 战术走廊联合精确剪枝：前 6 主变保持全窗口精确估值，第 7 个起以
            // min(第 6 主变精确分, 最优分 - 走廊带宽) 作为零窗口下界截断劣着；
            // 凡可能进入前 6 推荐或安全走廊的候选均自动触发全窗口重搜，杜绝零窗口上界伪高分倒挂！
            if (idx < MULTIPV_K) {
                *out_use_w = false;
                return -win_sc;
            }
            *out_use_w = true;
            if (cur_best_tot >= win_sc * 0.5 && !has_kth) {
                return std::max(-win_sc, std::min(win_sc - 0.5, cur_best_tot + sp.r_pen - 20.0));
            }
            double corridor_floor = cur_best_tot - corridor_margin;
            double multipv_floor = has_kth ? (kth_exact_tot - 0.25) : (cur_best_tot - std::max(corridor_margin, 60.0));
            double target_tot = std::min(corridor_floor, multipv_floor);
            if (target_tot >= win_sc * 0.5) {
                return std::max(-win_sc, std::min(win_sc - 0.5, target_tot + sp.r_pen - 0.5));
            }
            return std::max(-win_sc, std::min(win_sc - 1.0, target_tot - sp.adj_offset));
        }
        *out_use_w = true;
        if (cur_best_tot >= win_sc * 0.5) {
            return std::max(-win_sc, std::min(win_sc - 0.5, cur_best_tot + sp.r_pen - 0.5));
        }
        return std::max(-win_sc, std::min(win_sc - 1.0, cur_best_tot - sp.adj_offset - win_margin));
    };

    if (is_stopped() ||
        (has_deadline_ && std::chrono::steady_clock::now().time_since_epoch() >= deadline_)) {
        set_stopped(true);
        return results;
    }

    JunqiBoard root_b = board_from_blob(root_blob);

    // 当启用多核模式 (num_threads > 1) 时，从 d=1 起全程挂载 2^20 容量 Hyatt 64-bit XOR 无锁共享置换表，
    // 使迭代加深各层及 #0 PV 预热子树对全部工作核零锁实时可见；num_threads <= 1 保持原 double TT 逐位等价。
    const bool use_shared_tt = (num_threads > 1);
    if (use_shared_tt) {
        shared_tt_.ensure_init(1u << 20);
        this->active_shared_tt_ = &shared_tt_;
    } else {
        this->active_shared_tt_ = nullptr;
    }
    struct SharedTTResetGuard {
        ExpertSearch* self;
        ~SharedTTResetGuard() { self->active_shared_tt_ = nullptr; }
    } tt_guard{this};

    // 1. YBWC 主变先行（PV Move #0）：d>=3 限时模式下启用两级精确根渴望窗口（Aspiration Window），
    //    在不损失任何分值精确度的前提下压缩串行瓶颈节点数，加速唤醒多核并行池并提升共享 TT 有效深度。
    atomic_stop_.store(stopped, std::memory_order_relaxed);
    shared_stop_ = &atomic_stop_;
    in_null_move_ = false;
    {
        bool ex0 = true;
        double v0 = 0.0;
        const RootCandSpec& sp0 = cands[0];
        const bool use_asp0 = (
            use_lmr &&
            depth >= 3 &&
            !sp0.is_terminal_move &&
            sp0.act.kind == ActionKind::MOVE &&
            sp0.has_prev_val &&
            std::abs(sp0.prev_val) < win_sc * 0.5
        );
        if (use_asp0) {
            JunqiBoard nxt0 = board_from_blob(sp0.child_blob);
            const bool root_chase0 =
                perpetual_chase_loss && root_b.cells[sp0.act.to].is_empty() &&
                is_strict_chase_cpp(root_b, sp0.act, nxt0);
            double delta = 26.0;
            double asp_alpha = std::max(-win_sc, sp0.prev_val - delta);
            double asp_beta = std::min(win_sc, sp0.prev_val + delta);
            while (true) {
                path_.clear();
                if (!base_path_.empty()) {
                    path_.push_back(PathStep{base_path_[0], static_cast<int>(root_b.turn), root_chase0});
                }
                prev_move_stack_[0] = sp0.act;
                has_prev_stack_[0] = true;
                v0 = -negamax_(nxt0, depth - 1, 1, -asp_beta, -asp_alpha);
                if (is_stopped()) break;
                const bool low_ok = (v0 > asp_alpha) || (asp_alpha <= -win_sc);
                const bool high_ok = (v0 < asp_beta) || (asp_beta >= win_sc);
                if (low_ok && high_ok) {
                    ex0 = true;
                    break;
                }
                if (!low_ok) {
                    if (delta < 120.0) {
                        asp_alpha = std::max(-win_sc, v0 - 110.0);
                        delta = 150.0;
                    } else {
                        asp_alpha = -win_sc;
                        delta = win_sc;
                    }
                } else {
                    if (delta < 120.0) {
                        asp_beta = std::min(win_sc, v0 + 110.0);
                        delta = 150.0;
                    } else {
                        asp_beta = win_sc;
                        delta = win_sc;
                    }
                }
            }
        } else {
            v0 = eval_single_root_cand_(root_b, sp0, 0, depth, false, -win_sc, &ex0);
        }
        if (is_stopped()) {
            set_stopped(true);
            shared_stop_ = nullptr;
            if (depth <= 1) {
                results[0] = RootCandResult{v0, ex0, true};
            }
            return results;
        }
        results[0] = RootCandResult{v0, ex0, true};
    }

    if (n == 1) {
        shared_stop_ = nullptr;
        tt_store(root_b.compute_zobrist(), depth, results[0].val, TT_FLAG_EXACT, cands[0].act);
        return results;
    }

    double best_total = compute_total(results[0].val, cands[0]);
    double best_raw = results[0].val;
    Action best_act = cands[0].act;
    record_exact_tot(best_total);

    int eff_threads = std::max(1, std::min<int>(num_threads, static_cast<int>(n - 1)));
    if (depth <= 1) eff_threads = 1;  // d=1 仅微秒级，免除线程唤醒开销（已写入 shared_tt_ 供 d>=2 继承）

    if (eff_threads == 1) {
        // 单线程零开销快路径（num_threads==1 时与历史串行循环逐位等价 + MultiPV/走廊窗口剪枝）
        for (size_t i = 1; i < n; ++i) {
            if (has_deadline_ && std::chrono::steady_clock::now().time_since_epoch() >= deadline_) {
                set_stopped(true);
            }
            if (is_stopped()) {
                set_stopped(true);
                break;
            }
            bool use_w = false;
            bool has_kth = (top_exact_totals.size() >= MULTIPV_K);
            double kth_tot = has_kth ? top_exact_totals[MULTIPV_K - 1] : best_total;
            double a_need = compute_alpha(i, best_total, kth_tot, has_kth, cands[i], &use_w);
            bool ex = false;
            double v = eval_single_root_cand_(root_b, cands[i], i, depth, use_w, a_need, &ex);
            if (depth > 1 && is_stopped()) {
                set_stopped(true);
                break;
            }
            results[i] = RootCandResult{v, ex, true};
            double tot = compute_total(v, cands[i]);
            if (ex) {
                record_exact_tot(tot);
                if (tot > best_total) {
                    best_total = tot;
                    best_raw = v;
                    best_act = cands[i].act;
                }
            }
        }
        shared_stop_ = nullptr;
        if (!is_stopped()) {
            tt_store(root_b.compute_zobrist(), depth, best_raw, TT_FLAG_EXACT, best_act);
        }
        return results;
    }

    // 2. 多核并行分发 #1 .. n-1（主实例作 Worker 0，持久化 helpers_ 作 Worker 1..eff_threads-1，全核零锁共享 shared_tt_）
    const size_t need_helpers = static_cast<size_t>(eff_threads - 1);
    while (helpers_.size() < need_helpers) {
        helpers_.push_back(std::make_unique<ExpertSearch>());
    }

    const auto base_hist_snap = this->history_;
    uint64_t root_zk = root_b.compute_zobrist();
    tt_store(root_zk, depth, results[0].val, TT_FLAG_LOWER_BOUND, cands[0].act);
    for (size_t hi = 0; hi < need_helpers; ++hi) {
        ExpertSearch& h = *helpers_[hi];
        h.w = this->w;
        h.qsearch_depth = this->qsearch_depth;
        h.use_lmr = this->use_lmr;
        h.perpetual_chase_loss = this->perpetual_chase_loss;
        h.has_deadline_ = this->has_deadline_;
        h.deadline_ = this->deadline_;
        h.in_null_move_ = false;
        h.set_stopped(false);
        h.shared_stop_ = &atomic_stop_;
        h.active_shared_tt_ = &shared_tt_;
        h.base_path_ = this->base_path_;
        h.reset_stats();
        h.killers_ = this->killers_;
        h.killer_n_ = this->killer_n_;
        h.history_ = this->history_;
        h.countermoves_ = this->countermoves_;
        h.has_cm_ = this->has_cm_;
    }

    std::atomic<size_t> next_idx{1};
    std::mutex best_mtx;

    auto worker_fn = [&](ExpertSearch* eng) {
        JunqiBoard local_root = root_b;
        while (true) {
            if (atomic_stop_.load(std::memory_order_relaxed)) {
                eng->stopped = true;
                break;
            }
            if (eng->has_deadline_ &&
                std::chrono::steady_clock::now().time_since_epoch() >= eng->deadline_) {
                eng->stopped = true;
                atomic_stop_.store(true, std::memory_order_relaxed);
                break;
            }
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n) break;

            double snap_best;
            double snap_kth;
            bool snap_has_kth;
            {
                std::lock_guard<std::mutex> lk(best_mtx);
                snap_best = best_total;
                snap_has_kth = (top_exact_totals.size() >= MULTIPV_K);
                snap_kth = snap_has_kth ? top_exact_totals[MULTIPV_K - 1] : best_total;
            }
            bool use_w = false;
            double a_need = compute_alpha(idx, snap_best, snap_kth, snap_has_kth, cands[idx], &use_w);
            bool ex = false;
            double v = eng->eval_single_root_cand_(local_root, cands[idx], idx, depth, use_w, a_need, &ex);
            if (eng->stopped || atomic_stop_.load(std::memory_order_relaxed)) {
                eng->stopped = true;
                atomic_stop_.store(true, std::memory_order_relaxed);
                break;
            }
            results[idx] = RootCandResult{v, ex, true};
            if (ex) {
                double tot = compute_total(v, cands[idx]);
                std::lock_guard<std::mutex> lk(best_mtx);
                record_exact_tot(tot);
                if (tot > best_total) {
                    best_total = tot;
                    best_raw = v;
                    best_act = cands[idx].act;
                }
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(need_helpers);
    for (size_t hi = 0; hi < need_helpers; ++hi) {
        pool.emplace_back(worker_fn, helpers_[hi].get());
    }
    worker_fn(this);
    for (auto& th : pool) {
        if (th.joinable()) th.join();
    }

    shared_stop_ = nullptr;
    for (size_t hi = 0; hi < need_helpers; ++hi) {
        ExpertSearch& h = *helpers_[hi];
        h.shared_stop_ = nullptr;
        h.active_shared_tt_ = nullptr;
        if (h.stopped) this->set_stopped(true);
        this->stats.nodes += h.stats.nodes;
        this->stats.qnodes += h.stats.qnodes;
        this->stats.chance_nodes += h.stats.chance_nodes;
        this->stats.star1_cutoffs += h.stats.star1_cutoffs;
        this->stats.pvs_researches += h.stats.pvs_researches;
        this->stats.lmr_reductions += h.stats.lmr_reductions;
        this->stats.lmr_researches += h.stats.lmr_researches;
        this->stats.tt_hits += h.stats.tt_hits;
        for (size_t hk = 0; hk < NUM_CELLS * NUM_CELLS; ++hk) {
            int dh = h.history_[hk] - base_hist_snap[hk];
            if (dh > 0) {
                int nv = this->history_[hk] + ((dh + 1) >> 1);
                this->history_[hk] = (nv > MAX_HISTORY) ? MAX_HISTORY : nv;
            }
            if (!this->has_cm_[hk] && h.has_cm_[hk]) {
                this->countermoves_[hk] = h.countermoves_[hk];
                this->has_cm_[hk] = true;
            }
        }
    }
    if (atomic_stop_.load(std::memory_order_relaxed)) {
        this->set_stopped(true);
    }
    if (!this->is_stopped()) {
        tt_store(root_zk, depth, best_raw, TT_FLAG_EXACT, best_act);
    }
    return results;
}

}  // namespace junqi
