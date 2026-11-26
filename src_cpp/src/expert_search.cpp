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

}  // namespace

// ---------------------------------------------------------------- 基础设施

void ExpertSearch::clear_heuristics() {
    killers_.fill({});
    killer_n_.fill(0);
    history_.fill(0);
}

void ExpertSearch::clear_tt() {
    if (tt_.empty()) {
        tt_.resize(1u << 18);
        tt_mask_ = tt_.size() - 1;
    }
    for (auto& e : tt_) e.used = false;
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

bool ExpertSearch::in_path(uint64_t key) const {
    for (uint64_t k : path_) {
        if (k == key) return true;
    }
    return false;
}

void ExpertSearch::tt_store(uint64_t key, int depth, double score, int flag,
                            const Action& mv) {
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

    std::vector<Action> moves, flips;
    moves.reserve(acts.size());
    flips.reserve(acts.size());
    for (const Action& a : acts) {
        if (a.kind == ActionKind::MOVE) moves.push_back(a);
        else flips.push_back(a);
    }

    if (flips.size() > 5) {
        std::stable_sort(flips.begin(), flips.end(),
                         [&](const Action& x, const Action& y) {
                             return _score_action(b, x) > _score_action(b, y);
                         });
        size_t mf = moves.empty() ? 8 : 3;
        if (flips.size() > mf) flips.resize(mf);
    }

    std::vector<Action> merged = moves;
    merged.insert(merged.end(), flips.begin(), flips.end());
    std::stable_sort(merged.begin(), merged.end(),
                     [&](const Action& x, const Action& y) {
                         return _score_action(b, x) > _score_action(b, y);
                     });
    cur_has_tt_ = false;
    return merged;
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

    auto child_value = [&](JunqiBoard& child) -> double {
        if (child.is_terminal()) {
            if (child.winner == -1) return 0.0;
            double win = EXPERT_WIN_SCORE - child.ply;
            return (child.winner == static_cast<int>(child.turn)) ? win : -win;
        }
        if (flip_qdepth > 0) {
            if (local_needs_qs) {
                double q_val = _qsearch(child, -EXPERT_WIN_SCORE, EXPERT_WIN_SCORE, flip_qdepth);
                if (quiet_1ply_delta > 0.0) {
                    double s_val = eval_expert_board(child, static_cast<int>(child.turn), w, false);
                    return std::max(q_val, s_val + quiet_1ply_delta);
                }
                return q_val;
            }
            double s_val = eval_expert_board(child, static_cast<int>(child.turn), w, false);
            double best_d = std::max(ambient_qdelta, quiet_1ply_delta);
            if (s_val + best_d >= EXPERT_WIN_SCORE * 0.5) {
                return _qsearch(child, -EXPERT_WIN_SCORE, EXPERT_WIN_SCORE, flip_qdepth);
            }
            return s_val + best_d;
        }
        return eval_expert_board(child, static_cast<int>(child.turn), w, false);
    };

    bool allow_restricted_star1 = (ply_depth == 1 && depth >= 3 && in_tactical);

    // 几率前沿截断：深层直接求解析期望，杜绝 (24)^d 组合爆炸
    if ((depth <= 1 || ply_depth >= 1) && !allow_restricted_star1) {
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

    double max_pv = 0.0;
    for (double v : w.piece) max_pv = std::max(max_pv, v);
    if (max_pv <= 0.0) max_pv = 135.0;
    const double v_bound = (total_hidden <= 6)
                               ? static_cast<double>(EXPERT_WIN_SCORE)
                               : std::max(600.0, max_pv * 8.0);
    const double v_max = v_bound;
    const double v_min = -v_bound;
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

    for (size_t i = 0; i < outcomes.size(); ++i) {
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
            v = -negamax_(child, outcome_depth[i], ply_depth + 1, -EXPERT_WIN_SCORE, EXPERT_WIN_SCORE);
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
    if (in_path(zk)) return 0.0;

    double tb_score = 0.0;
    if (probe_endgame_tb(b, &tb_score)) {
        return tb_score;
    }

    bool has_tt_move = false;
    Action tt_move{};
    double cut = 0.0;
    bool cut_ok = tt_lookup(zk, depth, alpha, beta, &has_tt_move, &tt_move, &cut);
    if (cut_ok && ply_depth > 0) return cut;

    std::vector<Action> acts = b.legal_actions();
    if (acts.empty()) return -(EXPERT_WIN_SCORE - b.ply);

    OrderCtx ctx;
    ctx.has_tt_move = has_tt_move;
    ctx.tt_move = tt_move;
    ctx.ply_depth = ply_depth;
    std::vector<Action> ordered = order_actions(b, acts, ctx);

    double best_score = NEG_INF;
    Action best_act = ordered[0];
    int flag = TT_FLAG_UPPER_BOUND;

    path_.push_back(zk);
    for (size_t i = 0; i < ordered.size(); ++i) {
        if (stopped) break;
        const Action a = ordered[i];
        double score;
        if (a.kind == ActionKind::FLIP) {
            score = chance_flip_(b, a.frm, depth, ply_depth, alpha, beta);
        } else {
            JunqiBoard child = b;
            apply_expert(child, a);
            if (i == 0) {
                score = -negamax_(child, depth - 1, ply_depth + 1, -beta, -alpha);
            } else {
                score = -negamax_(child, depth - 1, ply_depth + 1, -alpha - 0.05, -alpha);
                if (alpha < score && score < beta && !stopped) {
                    stats.pvs_researches++;
                    score = -negamax_(child, depth - 1, ply_depth + 1, -beta, -alpha);
                }
            }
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
    path_.pop_back();

    if (!stopped) tt_store(zk, depth, best_score, flag, best_act);
    return best_score;
}

// ---------------------------------------------------------------- 顶层入口

void ExpertSearch::set_root_blob(const std::string& blob) {
    JunqiBoard b = board_from_blob(blob);
    base_path_.clear();
    base_path_.push_back(b.compute_zobrist());
}

void ExpertSearch::clear_root_path() {
    base_path_.clear();
}

double ExpertSearch::negamax_blob(const std::string& blob, int depth, int ply_depth,
                                  double alpha, double beta) {
    JunqiBoard b = board_from_blob(blob);
    path_ = base_path_;
    return negamax_(b, depth, ply_depth, alpha, beta);
}

double ExpertSearch::chance_flip_blob(const std::string& blob, int pos, int depth,
                                      int ply_depth, double alpha, double beta) {
    JunqiBoard b = board_from_blob(blob);
    path_ = base_path_;
    return chance_flip_(b, static_cast<uint8_t>(pos), depth, ply_depth, alpha, beta);
}

double ExpertSearch::eval_single_root_cand_(JunqiBoard& root_b, const RootCandSpec& spec,
                                            int depth, bool use_window, double alpha_needed,
                                            bool* out_exact) {
    if (spec.is_terminal_move) {
        *out_exact = true;
        return spec.terminal_val;
    }
    const double win_sc = static_cast<double>(EXPERT_WIN_SCORE);
    if (spec.act.kind == ActionKind::MOVE) {
        JunqiBoard nxt = board_from_blob(spec.child_blob);
        path_ = base_path_;
        if (use_window && alpha_needed > -win_sc + 2.0) {
            double val = -negamax_(nxt, depth - 1, 1, -alpha_needed - 0.05, -alpha_needed);
            *out_exact = false;
            bool is_stopped = stopped || (shared_stop_ != nullptr && shared_stop_->load(std::memory_order_relaxed));
            if (val > alpha_needed && !is_stopped) {
                path_ = base_path_;
                val = -negamax_(nxt, depth - 1, 1, -win_sc, -alpha_needed);
                *out_exact = true;
            }
            return val;
        }
        *out_exact = true;
        return -negamax_(nxt, depth - 1, 1, -win_sc, win_sc);
    } else {
        JunqiBoard b_copy = root_b;
        path_ = base_path_;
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

    const double win_sc = static_cast<double>(EXPERT_WIN_SCORE);
    auto compute_total = [&](double val, const RootCandSpec& sp) -> double {
        double soft_scale = (std::abs(val) >= win_sc * 0.5) ? 0.01 : 1.0;
        double bonus_part = sp.adj_offset + sp.r_pen;
        return (val - sp.r_pen) + soft_scale * bonus_part;
    };

    auto compute_alpha = [&](size_t idx, double cur_best_tot, const RootCandSpec& sp, bool* out_use_w) -> double {
        if (idx == 0 || cur_best_tot <= -win_sc * 0.5) {
            *out_use_w = false;
            return -win_sc;
        }
        if (exact_all) {
            // 战术走廊窗口剪枝：前 3 主变保持全窗口精确估值，第 4 个起以走廊下界 alpha_needed 截断劣着，
            // 凡进入走廊的候选均自动触发全窗口重搜，确保走廊内分值 100% 精确无损！
            if (idx < 3) {
                *out_use_w = false;
                return -win_sc;
            }
            *out_use_w = true;
            if (cur_best_tot >= win_sc * 0.5) {
                return std::max(-win_sc, std::min(win_sc - 0.5, cur_best_tot + sp.r_pen - 20.0));
            }
            return std::max(-win_sc, std::min(win_sc - 1.0, cur_best_tot - sp.adj_offset - corridor_margin));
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

    // 1. YBWC 主变先行（PV Move #0）：在主搜索核全窗口跑完第 0 候选，预热主 TT 并建立紧致下界 cur_best_total
    atomic_stop_.store(stopped, std::memory_order_relaxed);
    shared_stop_ = &atomic_stop_;
    {
        bool ex0 = true;
        double v0 = eval_single_root_cand_(root_b, cands[0], depth, false, -win_sc, &ex0);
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

    int eff_threads = std::max(1, std::min<int>(num_threads, static_cast<int>(n - 1)));
    if (depth <= 1) eff_threads = 1;  // d=1 仅微秒级，免除线程唤醒开销

    if (eff_threads == 1) {
        // 单线程零开销快路径（与历史串行循环逐位等价 + 走廊窗口剪枝）
        for (size_t i = 1; i < n; ++i) {
            if (has_deadline_ && std::chrono::steady_clock::now().time_since_epoch() >= deadline_) {
                set_stopped(true);
            }
            if (is_stopped()) {
                set_stopped(true);
                break;
            }
            bool use_w = false;
            double a_need = compute_alpha(i, best_total, cands[i], &use_w);
            bool ex = false;
            double v = eval_single_root_cand_(root_b, cands[i], depth, use_w, a_need, &ex);
            if (depth > 1 && is_stopped()) {
                set_stopped(true);
                break;
            }
            results[i] = RootCandResult{v, ex, true};
            double tot = compute_total(v, cands[i]);
            if (ex && tot > best_total) {
                best_total = tot;
                best_raw = v;
                best_act = cands[i].act;
            }
        }
        shared_stop_ = nullptr;
        if (!is_stopped()) {
            tt_store(root_b.compute_zobrist(), depth, best_raw, TT_FLAG_EXACT, best_act);
        }
        return results;
    }

    // 2. 多核并行分发 #1 .. n-1（主实例作 Worker 0，持久化 helpers_ 作 Worker 1..eff_threads-1）
    const size_t need_helpers = static_cast<size_t>(eff_threads - 1);
    while (helpers_.size() < need_helpers) {
        auto h = std::make_unique<ExpertSearch>();
        h->clear_tt();
        helpers_.push_back(std::move(h));
    }

    uint64_t root_zk = root_b.compute_zobrist();
    for (size_t hi = 0; hi < need_helpers; ++hi) {
        ExpertSearch& h = *helpers_[hi];
        h.w = this->w;
        h.qsearch_depth = this->qsearch_depth;
        h.has_deadline_ = this->has_deadline_;
        h.deadline_ = this->deadline_;
        h.set_stopped(false);
        h.shared_stop_ = &atomic_stop_;
        h.base_path_ = this->base_path_;
        h.reset_stats();
        h.killers_ = this->killers_;
        h.killer_n_ = this->killer_n_;
        h.tt_store(root_zk, depth, results[0].val, TT_FLAG_LOWER_BOUND, cands[0].act);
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
            {
                std::lock_guard<std::mutex> lk(best_mtx);
                snap_best = best_total;
            }
            bool use_w = false;
            double a_need = compute_alpha(idx, snap_best, cands[idx], &use_w);
            bool ex = false;
            double v = eng->eval_single_root_cand_(local_root, cands[idx], depth, use_w, a_need, &ex);
            if (eng->stopped || atomic_stop_.load(std::memory_order_relaxed)) {
                eng->stopped = true;
                atomic_stop_.store(true, std::memory_order_relaxed);
                break;
            }
            results[idx] = RootCandResult{v, ex, true};
            if (ex) {
                double tot = compute_total(v, cands[idx]);
                std::lock_guard<std::mutex> lk(best_mtx);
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
        if (h.stopped) this->set_stopped(true);
        this->stats.nodes += h.stats.nodes;
        this->stats.qnodes += h.stats.qnodes;
        this->stats.chance_nodes += h.stats.chance_nodes;
        this->stats.star1_cutoffs += h.stats.star1_cutoffs;
        this->stats.pvs_researches += h.stats.pvs_researches;
        this->stats.tt_hits += h.stats.tt_hits;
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
