#include "eval_expert.h"
#include "nnue.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <vector>

namespace junqi {

namespace {

// 战斗结算，等价于 junqi/rules.py::battle
enum : int { BR_ATTACKER = 0, BR_DEFENDER = 1, BR_BOTH = 2 };

inline int battle_res(int a, int d) {
    if (d == 22) return BR_ATTACKER;                          // 军旗
    if (a == 20 || d == 20) return BR_BOTH;                   // 炸弹
    if (d == 21) return (a == 5) ? BR_ATTACKER : BR_DEFENDER; // 地雷
    if (a == d) return BR_BOTH;
    return (a > d) ? BR_ATTACKER : BR_DEFENDER;
}

inline const CellNeighbors& nb_of(int idx) {
    return get_expert_road_neighbors()[idx];
}

// 复刻 Python round(x, 3)：十进制四舍五入 + **银行家进位**（half-to-even）。
// fortress_score 的软分用到了它，简单用 std::round 会在 .5 处与 Python 分歧。
double py_round3(double x) {
    double scaled = x * 1000.0;
    double fl = std::floor(scaled);
    double frac = scaled - fl;
    double res;
    if (frac > 0.5) {
        res = fl + 1.0;
    } else if (frac < 0.5) {
        res = fl;
    } else {
        res = (std::fmod(fl, 2.0) == 0.0) ? fl : (fl + 1.0);
    }
    return res / 1000.0;
}

}  // namespace

// ---------------------------------------------------------------- 构建

ExpertState make_expert_state(const std::string& board_bytes,
                              const std::string& dead_bytes,
                              int turn, int ply, int quiet,
                              int seat0, int seat1,
                              bool flag_needs_mines_cleared,
                              bool flag_gong_only, bool hq_locks_pieces,
                              int no_capture_draw_plies) {
    ExpertState st;
    st.turn = turn;
    st.ply = ply;
    st.quiet = quiet;
    st.seat_color[0] = seat0;
    st.seat_color[1] = seat1;
    st.flag_needs_mines_cleared = flag_needs_mines_cleared;
    st.flag_gong_only = flag_gong_only;
    st.hq_locks_pieces = hq_locks_pieces;
    st.no_capture_draw_plies = no_capture_draw_plies;

    st.rank.fill(0);
    st.color.fill(0);
    st.revealed.fill(false);
    st.occupied.fill(false);
    for (int i = 0; i < NUM_CELLS; ++i) {
        uint8_t code = static_cast<uint8_t>(board_bytes[static_cast<size_t>(i)]);
        uint8_t rv = code & 0x1F;
        if (rv == 0) continue;
        st.rank[i] = rv;
        st.color[i] = (code >> 5) & 1;
        st.revealed[i] = (code & 0x40) != 0;
        st.occupied[i] = true;
        if (!st.revealed[i]) {
            st.hidden_count++;
        } else {
            int k = rank_kind(rv);
            if (k >= 0) st.revealed_count[st.color[i]][k]++;
        }
    }

    for (size_t i = 0; i < dead_bytes.size(); ++i) {
        uint8_t code = static_cast<uint8_t>(dead_bytes[i]);
        uint8_t rv = code & 0x1F;
        if (rv == 0) continue;
        int c = (code >> 5) & 1;
        int k = rank_kind(rv);
        if (k >= 0) st.dead_count[c][k]++;
        st.total_dead++;
    }
    return st;
}

// ---------------------------------------------------------------- fortress_score

double fortress_score_cpp(const ExpertState& st, int seat) {
    int my = st.seat_color[seat];
    if (my < 0) return 0.0;
    int opp = 1 - my;

    // 1. 己方明军旗（idx 升序首个）
    int flag_pos = -1;
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (st.occupied[i] && st.revealed[i] && st.color[i] == my && st.rank[i] == 22) {
            flag_pos = i;
            break;
        }
    }
    if (flag_pos < 0) return 0.0;

    // 2. 对方工兵是否全灭：= COMPOSITION − 阵亡（明子无论翻否都在盘上）
    int opp_engineers_alive = RANK_COMP[R_GONG] - st.dead_count[opp][R_GONG];

    // 永久墙
    bool perm_wall[NUM_CELLS];
    std::memset(perm_wall, 0, sizeof(perm_wall));
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (!st.occupied[i] || !st.revealed[i]) continue;
        if (st.color[i] == opp && st.rank[i] == 21) {
            perm_wall[i] = true;
        } else if (st.color[i] == my && st.rank[i] == 21 && opp_engineers_alive == 0) {
            perm_wall[i] = true;
        }
    }

    // 3. 敌方威胁源：所有暗子 + 对方非雷非旗明子
    std::vector<int> sources;
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (!st.occupied[i]) continue;
        if (!st.revealed[i] || (st.color[i] == opp && st.rank[i] != 21 && st.rank[i] != 22)) {
            sources.push_back(i);
        }
    }
    if (sources.empty()) return 1.0;

    // 4. 沿空格 BFS
    std::vector<char> vis(NUM_CELLS, 0);
    std::deque<int> q;
    for (int s : sources) {
        vis[s] = 1;
        q.push_back(s);
    }
    bool flag_reached = false;
    while (!q.empty()) {
        int cur = q.front();
        q.pop_front();
        if (cur == flag_pos) {
            flag_reached = true;
            break;
        }
        const CellNeighbors& nb = nb_of(cur);
        for (int k = 0; k < nb.count; ++k) {
            int nx = nb.neighbors[k];
            if (vis[nx]) continue;
            if (nx == flag_pos || !st.occupied[nx]) {
                vis[nx] = 1;
                q.push_back(nx);
            }
        }
    }
    if (!flag_reached) return 1.0;

    const CellNeighbors& fa = nb_of(flag_pos);
    if (fa.count == 0) return 0.0;
    int blocked = 0;
    for (int k = 0; k < fa.count; ++k) {
        int nx = fa.neighbors[k];
        if (perm_wall[nx]) {
            blocked++;
        } else if (st.occupied[nx] && st.revealed[nx] && st.color[nx] == my) {
            blocked++;
        }
    }
    return py_round3(0.3 * (static_cast<double>(blocked) / fa.count));
}

// ---------------------------------------------------------------- is_dead_draw

bool is_dead_draw_cpp(const ExpertState& st, bool ignore_quiet_limit) {
    int my = st.seat_color[st.turn];
    if (my < 0) return false;
    int opp = 1 - my;

    // 0. 规则层无吃子限步
    if (!ignore_quiet_limit && st.no_capture_draw_plies > 0 &&
        st.quiet >= st.no_capture_draw_plies) {
        return true;
    }
    if (st.hidden_count > 0) return false;

    int my_gong_alive = RANK_COMP[R_GONG] - st.dead_count[my][R_GONG];
    int opp_gong_alive = RANK_COMP[R_GONG] - st.dead_count[opp][R_GONG];

    int my_mines = 0, opp_mines = 0;
    std::vector<int> combat_my, combat_opp;
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (!st.occupied[i] || !st.revealed[i]) continue;
        if (st.rank[i] == 21) {
            if (st.color[i] == my) my_mines++;
            else opp_mines++;
            continue;
        }
        if (st.rank[i] == 22) continue;
        if (st.color[i] == my) combat_my.push_back(i);
        else combat_opp.push_back(i);
    }

    // 原型 1: 双无工兵死锁
    bool my_can_flag = true, opp_can_flag = true;
    if (st.flag_gong_only) {
        if (my_gong_alive == 0) my_can_flag = false;
        if (opp_gong_alive == 0) opp_can_flag = false;
    }
    if (st.flag_needs_mines_cleared) {
        if (my_gong_alive == 0 && opp_mines > 0) my_can_flag = false;
        if (opp_gong_alive == 0 && my_mines > 0) opp_can_flag = false;
    }

    if (!my_can_flag && !opp_can_flag) {
        if (combat_my.empty() && combat_opp.empty()) return true;
        if (combat_my.empty() || combat_opp.empty()) return false;

        int max_rank_my = 0, max_rank_opp = 0;
        bool has_zha_my = false, has_zha_opp = false;
        for (int p : combat_my) {
            if (st.rank[p] == 20) has_zha_my = true;
            else max_rank_my = std::max<int>(max_rank_my, st.rank[p]);
        }
        for (int p : combat_opp) {
            if (st.rank[p] == 20) has_zha_opp = true;
            else max_rank_opp = std::max<int>(max_rank_opp, st.rank[p]);
        }

        bool can_kill_opp_max = (max_rank_opp == 0) || (max_rank_my >= max_rank_opp) || has_zha_my;
        bool can_kill_my_max = (max_rank_my == 0) || (max_rank_opp >= max_rank_my) || has_zha_opp;

        if (!can_kill_opp_max && !can_kill_my_max) {
            std::vector<int> ranks_my, ranks_opp;
            for (int p : combat_my) ranks_my.push_back(st.rank[p]);
            for (int p : combat_opp) ranks_opp.push_back(st.rank[p]);
            std::sort(ranks_my.begin(), ranks_my.end());
            std::sort(ranks_opp.begin(), ranks_opp.end());
            if (ranks_my == ranks_opp) return true;
        }

        bool camp_standoff = (ignore_quiet_limit || st.quiet >= 12);

        if (!can_kill_opp_max) {
            int opp_dominating = 0, opp_reducible = 0;
            for (int p : combat_opp) {
                if (st.rank[p] != 20 && st.rank[p] > max_rank_my) opp_dominating++;
                if (st.rank[p] == 20 || st.rank[p] >= max_rank_my) opp_reducible++;
            }
            int my_in_camps = 0;
            for (int p : combat_my) if (is_camp_idx(p)) my_in_camps++;
            bool all_in_camps = (my_in_camps == static_cast<int>(combat_my.size()));
            bool instant_1v2_lock = (combat_opp.size() == 1 && combat_my.size() >= 2 && all_in_camps);
            if (static_cast<int>(combat_my.size()) >= 2 && opp_dominating <= 1 &&
                opp_reducible < static_cast<int>(combat_my.size()) + 1 &&
                static_cast<int>(combat_opp.size()) <= static_cast<int>(combat_my.size()) + 1 &&
                all_in_camps && (instant_1v2_lock || camp_standoff)) {
                return true;
            }
        }
        if (!can_kill_my_max) {
            int my_dominating = 0, my_reducible = 0;
            for (int p : combat_my) {
                if (st.rank[p] != 20 && st.rank[p] > max_rank_opp) my_dominating++;
                if (st.rank[p] == 20 || st.rank[p] >= max_rank_opp) my_reducible++;
            }
            int opp_in_camps = 0;
            for (int p : combat_opp) if (is_camp_idx(p)) opp_in_camps++;
            bool all_opp_in_camps = (opp_in_camps == static_cast<int>(combat_opp.size()));
            bool instant_1v2_lock = (combat_my.size() == 1 && combat_opp.size() >= 2 && all_opp_in_camps);
            if (static_cast<int>(combat_opp.size()) >= 2 && my_dominating <= 1 &&
                my_reducible < static_cast<int>(combat_opp.size()) + 1 &&
                static_cast<int>(combat_my.size()) <= static_cast<int>(combat_opp.size()) + 1 &&
                all_opp_in_camps && (instant_1v2_lock || camp_standoff)) {
                return true;
            }
        }
    }

    // 原型 2: 1v1 追逐死锁（与 Python analysis.py 逐项对齐：前提为双方均已永久丧失扛旗能力）
    if (!my_can_flag && !opp_can_flag &&
        combat_my.size() == 1 && combat_opp.size() == 1 && st.hidden_count == 0 &&
        st.total_dead >= 30) {
        int pos_m = combat_my[0], pos_o = combat_opp[0];
        int r_m = st.rank[pos_m], r_o = st.rank[pos_o];
        if (r_m == r_o && r_m != 20) return true;
        if (r_m != r_o && r_m != 20 && r_o != 20) {
            int inferior_pos = (r_m > r_o) ? pos_o : pos_m;
            if (is_camp_idx(inferior_pos)) {
                bool has_adj_empty_camp = false;
                const CellNeighbors& inb = nb_of(inferior_pos);
                for (int k = 0; k < inb.count; ++k) {
                    int nx = inb.neighbors[k];
                    if (is_camp_idx(nx) && !st.occupied[nx]) {
                        has_adj_empty_camp = true;
                        break;
                    }
                }
                if (ignore_quiet_limit || st.quiet >= 12 || (st.ply >= 120 && has_adj_empty_camp)) return true;
            }
            if ((ignore_quiet_limit || st.quiet >= 12) && r_m < r_o) {
                const CellNeighbors& nb = nb_of(inferior_pos);
                for (int k = 0; k < nb.count; ++k) {
                    int nx = nb.neighbors[k];
                    if (is_camp_idx(nx) && !st.occupied[nx]) return true;
                }
            }
        }
    }

    // 原型 3: 地雷物理阻断
    if (!my_can_flag && !opp_can_flag && !combat_my.empty() && !combat_opp.empty()) {
        bool impassable[NUM_CELLS];
        std::memset(impassable, 0, sizeof(impassable));
        for (int i = 0; i < NUM_CELLS; ++i) {
            if (st.occupied[i] && st.revealed[i] && (st.rank[i] == 21 || st.rank[i] == 22)) {
                impassable[i] = true;
            }
        }
        std::vector<char> vis(NUM_CELLS, 0);
        std::deque<int> q;
        for (int p : combat_my) {
            vis[p] = 1;
            q.push_back(p);
        }
        std::vector<char> opp_pos(NUM_CELLS, 0);
        for (int p : combat_opp) opp_pos[p] = 1;

        bool can_reach_opp = false;
        while (!q.empty()) {
            int cur = q.front();
            q.pop_front();
            if (opp_pos[cur]) {
                can_reach_opp = true;
                break;
            }
            const CellNeighbors& nb = nb_of(cur);
            for (int k = 0; k < nb.count; ++k) {
                int nx = nb.neighbors[k];
                if (!vis[nx] && !impassable[nx]) {
                    vis[nx] = 1;
                    q.push_back(nx);
                }
            }
        }
        if (!can_reach_opp) return true;
    }

    return false;
}

// ---------------------------------------------------------------- evaluate_expert

double eval_expert_cpp(const ExpertState& st, int seat,
                       const ExpertWeights& w, bool ignore_rule_draw) {
    int my = st.seat_color[seat];
    if (my < 0) return 0.0;
    int opp = 1 - my;

    if (is_dead_draw_cpp(st, ignore_rule_draw)) return 0.0;

    // 1. 存活子力统计（COMPOSITION 序）
    int my_cnt[NUM_RANK_KINDS], opp_cnt[NUM_RANK_KINDS];
    for (int k = 0; k < NUM_RANK_KINDS; ++k) {
        my_cnt[k] = RANK_COMP[k] - st.dead_count[my][k];
        opp_cnt[k] = RANK_COMP[k] - st.dead_count[opp][k];
    }

    // 明子划分 + 梯队计数
    std::vector<int> rev_mine, rev_opp;
    bool my_rev_jun = false, opp_rev_jun = false;
    int my_rev_zha_cnt = 0, opp_rev_zha_cnt = 0;
    int my_rev_shi = 0, opp_rev_shi = 0;
    int my_rev_gong_cnt = 0, opp_rev_gong_cnt = 0;
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (!st.occupied[i] || !st.revealed[i]) continue;
        if (st.color[i] == my) {
            rev_mine.push_back(i);
            if (st.rank[i] == 12) my_rev_jun = true;
            else if (st.rank[i] == 11) my_rev_shi++;
            else if (st.rank[i] == 20) my_rev_zha_cnt++;
            else if (st.rank[i] == 5) my_rev_gong_cnt++;
        } else {
            rev_opp.push_back(i);
            if (st.rank[i] == 12) opp_rev_jun = true;
            else if (st.rank[i] == 11) opp_rev_shi++;
            else if (st.rank[i] == 20) opp_rev_zha_cnt++;
            else if (st.rank[i] == 5) opp_rev_gong_cnt++;
        }
    }
    bool my_rev_zha = my_rev_zha_cnt > 0;
    bool opp_rev_zha = opp_rev_zha_cnt > 0;

    // 2. 动态制霸系数与物质估值
    bool opp_has_si = opp_cnt[R_SI] > 0;
    bool my_has_si = my_cnt[R_SI] > 0;
    bool opp_has_jun = opp_cnt[R_JUN] > 0;
    bool my_has_jun = my_cnt[R_JUN] > 0;
    bool opp_has_zha = opp_cnt[R_ZHA] > 0;
    bool my_has_zha = my_cnt[R_ZHA] > 0;
    bool opp_has_gong = opp_cnt[R_GONG] > 0;
    bool my_has_gong = my_cnt[R_GONG] > 0;

    double mpv[32], opv[32];
    for (int i = 0; i < 32; ++i) {
        mpv[i] = w.piece[i];
        opv[i] = w.piece[i];
    }

    if (!opp_has_si && my_has_si) {
        mpv[13] += 20.0;
        if (!opp_has_zha) mpv[13] += 15.0;
    }
    if (!opp_has_si && !opp_has_jun && my_has_jun) mpv[12] += 15.0;
    if (!my_has_si && opp_has_si) {
        opv[13] += 20.0;
        if (!my_has_zha) opv[13] += 15.0;
    }
    if (!my_has_si && !my_has_jun && opp_has_jun) opv[12] += 15.0;

    // 2.2 二线梯队火力网
    double my_echelon = 0.0, opp_echelon = 0.0;
    if (!my_has_si && opp_has_si) {
        double units = (my_rev_jun ? 1.0 : 0.0) + 0.5 * std::min(2, my_rev_shi) +
                       (my_rev_zha ? 0.8 : 0.0);
        my_echelon = std::min(1.0, units / 2.0) * w.echelon_si_compensation;
    }
    if (!opp_has_si && my_has_si) {
        double units = (opp_rev_jun ? 1.0 : 0.0) + 0.5 * std::min(2, opp_rev_shi) +
                       (opp_rev_zha ? 0.8 : 0.0);
        opp_echelon = std::min(1.0, units / 2.0) * w.echelon_si_compensation;
    }

    double base_cmat_my = 0.0, base_cmat_opp = 0.0;
    for (int k = 0; k <= R_ZHA; ++k) {
        double bv_c = w.piece[RANK_VALS[k]];
        base_cmat_my += bv_c * my_cnt[k];
        base_cmat_opp += bv_c * opp_cnt[k];
    }
    double cmat_diff = base_cmat_my - base_cmat_opp;

    // 工兵全灭联动
    if (!opp_has_gong && my_has_gong) {
        double def_sc_my = (!w.use_dynamic_bomb && cmat_diff > 60.0)
                               ? std::max(0.0, std::min(1.0, 1.0 - (cmat_diff - 60.0) / 60.0))
                               : 1.0;
        mpv[21] += 15.0 * def_sc_my;
        mpv[22] += 25.0 * def_sc_my;
    } else if (!my_has_gong && opp_has_gong) {
        double def_sc_opp = (!w.use_dynamic_bomb && -cmat_diff > 60.0)
                                ? std::max(0.0, std::min(1.0, 1.0 - (-cmat_diff - 60.0) / 60.0))
                                : 1.0;
        opv[21] += 15.0 * def_sc_opp;
        opv[22] += 25.0 * def_sc_opp;
    } else if (!my_has_gong && !opp_has_gong) {
        mpv[21] = 10.0;
        opv[21] = 10.0;
        mpv[22] = 10.0;
        opv[22] = 10.0;
    }

    // 唯一工兵火种非线性溢价
    if (st.flag_needs_mines_cleared || st.flag_gong_only) {
        if (my_cnt[R_GONG] == 1 && opp_cnt[R_LEI] > 0) {
            double atk_sc_my = (!w.use_dynamic_bomb && -cmat_diff > 60.0)
                                   ? std::max(0.20, std::min(1.0, 1.0 - (-cmat_diff - 60.0) / 80.0))
                                   : 1.0;
            mpv[5] += 18.0 * atk_sc_my;
        }
        if (opp_cnt[R_GONG] == 1 && my_cnt[R_LEI] > 0) {
            double atk_sc_opp = (!w.use_dynamic_bomb && cmat_diff > 60.0)
                                    ? std::max(0.20, std::min(1.0, 1.0 - (cmat_diff - 60.0) / 80.0))
                                    : 1.0;
            opv[5] += 18.0 * atk_sc_opp;
        }
    }

    // 炸弹联动定价
    if (w.use_dynamic_bomb) {
        int best = -1;
        for (int k = 0; k < NUM_RANK_KINDS; ++k) {
            if (k == R_LEI || k == R_QI || k == R_ZHA) continue;
            if (opp_cnt[k] <= 0) continue;
            if (best < 0 || opv[RANK_VALS[k]] > opv[RANK_VALS[best]]) best = k;
        }
        if (best >= 0) mpv[20] = opv[RANK_VALS[best]] * w.bomb_ratio;
        else mpv[20] = opv[6] * w.bomb_ratio;  // PAI

        best = -1;
        for (int k = 0; k < NUM_RANK_KINDS; ++k) {
            if (k == R_LEI || k == R_QI || k == R_ZHA) continue;
            if (my_cnt[k] <= 0) continue;
            if (best < 0 || mpv[RANK_VALS[k]] > mpv[RANK_VALS[best]]) best = k;
        }
        if (best >= 0) opv[20] = mpv[RANK_VALS[best]] * w.bomb_ratio;
        else opv[20] = mpv[6] * w.bomb_ratio;
    } else {
        if (opp_has_si || opp_has_jun) {
            mpv[20] += 10.0;
        } else {
            double max_opp_v = -1.0;
            for (int k = 0; k < NUM_RANK_KINDS; ++k) {
                if (k == R_LEI || k == R_QI || k == R_ZHA) continue;
                if (opp_cnt[k] > 0) max_opp_v = std::max(max_opp_v, opv[RANK_VALS[k]]);
            }
            double cap = ((max_opp_v >= 0.0) ? max_opp_v : opv[6]) * 0.95;
            mpv[20] = std::min(mpv[20], cap);
        }
        if (my_has_si || my_has_jun) {
            opv[20] += 10.0;
        } else {
            double max_my_v = -1.0;
            for (int k = 0; k < NUM_RANK_KINDS; ++k) {
                if (k == R_LEI || k == R_QI || k == R_ZHA) continue;
                if (my_cnt[k] > 0) max_my_v = std::max(max_my_v, mpv[RANK_VALS[k]]);
            }
            double cap = ((max_my_v >= 0.0) ? max_my_v : mpv[6]) * 0.95;
            opv[20] = std::min(opv[20], cap);
        }
    }

    double my_material = 0.0, opp_material = 0.0;
    for (int k = 0; k < NUM_RANK_KINDS; ++k) {
        my_material += mpv[RANK_VALS[k]] * my_cnt[k];
    }
    for (int k = 0; k < NUM_RANK_KINDS; ++k) {
        opp_material += opv[RANK_VALS[k]] * opp_cnt[k];
    }
    double score = (my_material - opp_material) + (my_echelon - opp_echelon);

    // 2.3 已翻明炸弹活性威慑溢价 + 非对称攻城活工兵火种保护 + 重兵多核围营协同（与 Python eval_expert.py 逐位对齐）
    if (!w.use_dynamic_bomb) {
        if (my_rev_zha_cnt > 0) {
            if (opp_has_si || opp_has_jun) score += 12.0 * my_rev_zha_cnt;
            else if (opp_cnt[R_SHI] > 0) score += 5.0 * my_rev_zha_cnt;
        }
        if (opp_rev_zha_cnt > 0) {
            if (my_has_si || my_has_jun) score -= 12.0 * opp_rev_zha_cnt;
            else if (my_cnt[R_SHI] > 0) score -= 5.0 * opp_rev_zha_cnt;
        }

        double adv_my = std::max(0.0, std::min(1.0, (cmat_diff - 65.0) / 85.0));
        double adv_opp = std::max(0.0, std::min(1.0, (-cmat_diff - 65.0) / 85.0));
        if (st.flag_needs_mines_cleared || st.flag_gong_only) {
            if (adv_my > 0.0 && opp_cnt[R_LEI] >= 2 && my_rev_gong_cnt >= 1) {
                score += 38.0 * adv_my;
            }
            if (adv_opp > 0.0 && my_cnt[R_LEI] >= 2 && opp_rev_gong_cnt >= 1) {
                score -= 38.0 * adv_opp;
            }
        }

        int my_brass_cnt = my_cnt[R_SI] + my_cnt[R_JUN] + my_cnt[R_SHI];
        int opp_brass_cnt = opp_cnt[R_SI] + opp_cnt[R_JUN] + opp_cnt[R_SHI];
        if (adv_my > 0.0 && my_brass_cnt >= 2) {
            score += 14.0 * std::min(2, my_brass_cnt - 1) * adv_my;
        }
        if (adv_opp > 0.0 && opp_brass_cnt >= 2) {
            score -= 14.0 * std::min(2, opp_brass_cnt - 1) * adv_opp;
        }
    }

    bool my_unrev_zha = (my_cnt[R_ZHA] - my_rev_zha_cnt) > 0;
    bool opp_unrev_zha = (opp_cnt[R_ZHA] - opp_rev_zha_cnt) > 0;
    bool high_nuke_opp = (st.hidden_count >= 1 && st.hidden_count <= 6) && opp_unrev_zha;
    bool high_nuke_my = (st.hidden_count >= 1 && st.hidden_count <= 6) && my_unrev_zha;

    // 3.1 行营控制与营内围杀
    int my_half_c[2] = {0, 0};
    int opp_half_c[2] = {0, 0};
    for (int pos : rev_mine) {
        int pr = st.rank[pos];
        if (pr != 21 && pr != 22) my_half_c[pos < 30 ? 0 : 1]++;
    }
    for (int pos : rev_opp) {
        int pr = st.rank[pos];
        if (pr != 21 && pr != 22) opp_half_c[pos < 30 ? 0 : 1]++;
    }

    int my_camps = 0, opp_camps = 0;
    uint64_t my_sieged_opp_mask = 0, opp_sieged_my_mask = 0;
    for (int pos : rev_mine) {
        int pr = st.rank[pos];
        if (is_camp_idx(pos)) {
            my_camps++;
            score += w.camp_occ + 2.0;
            int half_idx = (pos < 30) ? 0 : 1;
            int center_idx = (pos < 30) ? 17 : 42;
            if (pos == center_idx) {
                if (st.hidden_count >= 20 && pr != 21 && pr != 22 && my_half_c[half_idx] <= 1) {
                    int empty_corners = 0;
                    const CellNeighbors& cnb = nb_of(pos);
                    for (int k = 0; k < cnb.count; ++k) {
                        int np = cnb.neighbors[k];
                        if (is_camp_idx(np) && !st.occupied[np]) empty_corners++;
                    }
                    double c_fac = (empty_corners >= 4) ? 0.05 : ((empty_corners == 3) ? 0.25 : 0.55);
                    score += w.camp_occ * c_fac;
                } else {
                    score += w.camp_occ * 0.55;
                }
            } else if (st.hidden_count >= 20 && pr != 21 && pr != 22 && !st.occupied[center_idx]) {
                int lock_ctrl = 0;
                const CellNeighbors& cnb = nb_of(pos);
                for (int k = 0; k < cnb.count; ++k) {
                    int np = cnb.neighbors[k];
                    if (is_camp_idx(np)) continue;
                    if (st.occupied[np] &&
                        (!st.revealed[np] ||
                         (st.color[np] == my && st.rank[np] != 21 && st.rank[np] != 22))) {
                        bool leaks_empty_camp = false;
                        const CellNeighbors& hnb = nb_of(np);
                        for (int j = 0; j < hnb.count; ++j) {
                            int c2 = hnb.neighbors[j];
                            if (is_camp_idx(c2) && !st.occupied[c2]) {
                                leaks_empty_camp = true;
                                break;
                            }
                        }
                        if (!leaks_empty_camp) lock_ctrl++;
                    }
                }
                score += w.camp_occ * 0.35 + (w.camp_occ * 0.10) * lock_ctrl;
            }
            if (pr == 20) score += (opp_has_si || opp_has_jun) ? 6.0 : 4.0;
            else if (pr == 13 && opp_has_zha) score += high_nuke_opp ? 16.0 : 10.0;
            else if (pr == 12 && (opp_has_zha || opp_has_si)) score += high_nuke_opp ? 9.0 : 6.0;
            if (pr != 21 && pr != 22) {
                int adj_hidden = 0, adj_friendly = 0;
                const CellNeighbors& nb = nb_of(pos);
                for (int k = 0; k < nb.count; ++k) {
                    int np = nb.neighbors[k];
                    if (st.occupied[np]) {
                        if (!st.revealed[np]) adj_hidden++;
                        else if (st.color[np] == my && st.rank[np] != 21 && st.rank[np] != 22) adj_friendly++;
                    }
                }
                score += (w.camp_occ * 0.04) * adj_hidden + (w.camp_occ * 0.10) * adj_friendly;
            }
            const CellNeighbors& nb2 = nb_of(pos);
            for (int k = 0; k < nb2.count; ++k) {
                int np = nb2.neighbors[k];
                if (!st.occupied[np] || !st.revealed[np] || st.color[np] != opp) continue;
                int res = battle_res(pr, st.rank[np]);
                if (is_camp_idx(np)) {
                    if (res == BR_ATTACKER) my_sieged_opp_mask |= (uint64_t{1} << np);
                } else if (res == BR_ATTACKER || res == BR_BOTH) {
                    my_sieged_opp_mask |= (uint64_t{1} << np);
                }
            }
        }
        if (is_hq_idx(pos) && pr != 22 && st.hq_locks_pieces) score += w.hq_locked;
    }
    for (int pos : rev_opp) {
        int pr = st.rank[pos];
        if (is_camp_idx(pos)) {
            opp_camps++;
            score -= (w.camp_occ + 2.0);
            int half_idx = (pos < 30) ? 0 : 1;
            int center_idx = (pos < 30) ? 17 : 42;
            if (pos == center_idx) {
                if (st.hidden_count >= 20 && pr != 21 && pr != 22 && opp_half_c[half_idx] <= 1) {
                    int empty_corners = 0;
                    const CellNeighbors& cnb = nb_of(pos);
                    for (int k = 0; k < cnb.count; ++k) {
                        int np = cnb.neighbors[k];
                        if (is_camp_idx(np) && !st.occupied[np]) empty_corners++;
                    }
                    double c_fac = (empty_corners >= 4) ? 0.05 : ((empty_corners == 3) ? 0.25 : 0.55);
                    score -= w.camp_occ * c_fac;
                } else {
                    score -= w.camp_occ * 0.55;
                }
            } else if (st.hidden_count >= 20 && pr != 21 && pr != 22 && !st.occupied[center_idx]) {
                int lock_ctrl = 0;
                const CellNeighbors& cnb = nb_of(pos);
                for (int k = 0; k < cnb.count; ++k) {
                    int np = cnb.neighbors[k];
                    if (is_camp_idx(np)) continue;
                    if (st.occupied[np] &&
                        (!st.revealed[np] ||
                         (st.color[np] == opp && st.rank[np] != 21 && st.rank[np] != 22))) {
                        bool leaks_empty_camp = false;
                        const CellNeighbors& hnb = nb_of(np);
                        for (int j = 0; j < hnb.count; ++j) {
                            int c2 = hnb.neighbors[j];
                            if (is_camp_idx(c2) && !st.occupied[c2]) {
                                leaks_empty_camp = true;
                                break;
                            }
                        }
                        if (!leaks_empty_camp) lock_ctrl++;
                    }
                }
                score -= w.camp_occ * 0.35 + (w.camp_occ * 0.10) * lock_ctrl;
            }
            if (pr == 20) score -= (my_has_si || my_has_jun) ? 6.0 : 4.0;
            else if (pr == 13 && my_has_zha) score -= high_nuke_my ? 16.0 : 10.0;
            else if (pr == 12 && (my_has_zha || my_has_si)) score -= high_nuke_my ? 9.0 : 6.0;
            if (pr != 21 && pr != 22) {
                int adj_hidden = 0, adj_friendly = 0;
                const CellNeighbors& nb = nb_of(pos);
                for (int k = 0; k < nb.count; ++k) {
                    int np = nb.neighbors[k];
                    if (st.occupied[np]) {
                        if (!st.revealed[np]) adj_hidden++;
                        else if (st.color[np] == opp && st.rank[np] != 21 && st.rank[np] != 22) adj_friendly++;
                    }
                }
                score -= (w.camp_occ * 0.04) * adj_hidden + (w.camp_occ * 0.10) * adj_friendly;
            }
            const CellNeighbors& nb2 = nb_of(pos);
            for (int k = 0; k < nb2.count; ++k) {
                int np = nb2.neighbors[k];
                if (!st.occupied[np] || !st.revealed[np] || st.color[np] != my) continue;
                int res = battle_res(pr, st.rank[np]);
                if (is_camp_idx(np)) {
                    if (res == BR_ATTACKER) opp_sieged_my_mask |= (uint64_t{1} << np);
                } else if (res == BR_ATTACKER || res == BR_BOTH) {
                    opp_sieged_my_mask |= (uint64_t{1} << np);
                }
            }
        }
        if (is_hq_idx(pos) && pr != 22 && st.hq_locks_pieces) score -= w.hq_locked;
    }
    auto popcnt64 = [](uint64_t v) -> int {
        int c = 0;
        while (v) { v &= (v - 1); ++c; }
        return c;
    };
    score += w.camp_siege * (popcnt64(my_sieged_opp_mask) - popcnt64(opp_sieged_my_mask));

    // 3.1.1 占营比例非线性矩阵增益
    int net_camps = my_camps - opp_camps;
    if (std::abs(net_camps) >= 2) {
        double sign = net_camps > 0 ? 1.0 : -1.0;
        int k = std::min(std::abs(net_camps), 6);
        double camp_factor;
        switch (k) {
            case 2: camp_factor = 1.0; break;
            case 3: camp_factor = 1.5; break;
            case 4: camp_factor = 2.2; break;
            case 5: camp_factor = 2.6; break;
            default: camp_factor = 3.0; break;
        }
        score += sign * camp_factor * w.camp_matrix_weight;
    }

    // 3.2 空行营控制权与中继推进
    double empty_camps_score = 0.0;
    bool used_my[NUM_CELLS], used_opp[NUM_CELLS];
    std::memset(used_my, 0, sizeof(used_my));
    std::memset(used_opp, 0, sizeof(used_opp));

    for (int ci = 0; ci < 10; ++ci) {
        int cp = get_expert_camp_order()[ci];
        if (st.occupied[cp]) continue;

        int my_reach[8], opp_reach[8];
        int my_n = 0, opp_n = 0;
        const CellNeighbors& cnb = nb_of(cp);
        for (int k = 0; k < cnb.count; ++k) {
            int np_ = cnb.neighbors[k];
            if (is_camp_idx(np_)) continue;
            if (!st.occupied[np_] || !st.revealed[np_]) continue;
            if (st.rank[np_] == 21 || st.rank[np_] == 22) continue;
            if (st.color[np_] == my && !used_my[np_]) my_reach[my_n++] = np_;
            else if (st.color[np_] == opp && !used_opp[np_]) opp_reach[opp_n++] = np_;
        }

        // 2 步通畅中继推进（注意：Python 外循环**不 break**，可累积多个候选）
        if (my_n == 0 && opp_n == 0) {
            for (int k = 0; k < cnb.count; ++k) {
                int np_ = cnb.neighbors[k];
                if (st.occupied[np_] || is_camp_idx(np_)) continue;
                const CellNeighbors& nnb = nb_of(np_);
                for (int j = 0; j < nnb.count; ++j) {
                    int n2 = nnb.neighbors[j];
                    if (is_camp_idx(n2)) continue;
                    if (!st.occupied[n2] || !st.revealed[n2]) continue;
                    if (st.rank[n2] == 21 || st.rank[n2] == 22) continue;
                    if (st.color[n2] == my && st.rank[n2] >= 11 && !used_my[n2]) {
                        if (my_n < 8) my_reach[my_n++] = n2;
                        break;
                    } else if (st.color[n2] == opp && st.rank[n2] >= 11 && !used_opp[n2]) {
                        if (opp_n < 8) opp_reach[opp_n++] = n2;
                        break;
                    }
                }
            }
        }

        if (my_n > 0 && opp_n == 0) {
            used_my[my_reach[0]] = true;
            bool has_major = false;
            for (int k = 0; k < my_n; ++k) if (st.rank[my_reach[k]] >= 11) has_major = true;
            empty_camps_score += has_major ? w.camp_occ * 0.25 : w.camp_occ * 0.15;
        } else if (opp_n > 0 && my_n == 0) {
            used_opp[opp_reach[0]] = true;
            bool has_major = false;
            for (int k = 0; k < opp_n; ++k) if (st.rank[opp_reach[k]] >= 11) has_major = true;
            empty_camps_score -= has_major ? w.camp_occ * 0.25 : w.camp_occ * 0.15;
        } else if (my_n > 0 && opp_n > 0) {
            used_my[my_reach[0]] = true;
            used_opp[opp_reach[0]] = true;
            int my_max = 0, opp_max = 0;
            for (int k = 0; k < my_n; ++k) my_max = std::max(my_max, (int)st.rank[my_reach[k]]);
            for (int k = 0; k < opp_n; ++k) opp_max = std::max(opp_max, (int)st.rank[opp_reach[k]]);
            if (my_max > opp_max) empty_camps_score += w.camp_occ * (my_max >= 11 ? 0.45 : 0.25);
            else if (opp_max > my_max) empty_camps_score -= w.camp_occ * (opp_max >= 11 ? 0.45 : 0.25);
        }
    }
    score += empty_camps_score;

    // 4. 机动力与死子/主力拥堵暴露惩罚
    int my_mobility = 0, opp_mobility = 0;
    for (int pos : rev_mine) {
        int pr = st.rank[pos];
        if (pr == 21 || pr == 22) continue;
        int moves = 0, adj_empty_camps = 0, only_empty_np = -1;
        const CellNeighbors& nb = nb_of(pos);
        for (int k = 0; k < nb.count; ++k) {
            int np = nb.neighbors[k];
            if (!st.occupied[np]) {
                moves++;
                only_empty_np = np;
                if (is_camp_idx(np)) adj_empty_camps++;
            } else if (st.revealed[np] && st.color[np] == opp && !is_camp_idx(np) &&
                       battle_res(pr, st.rank[np]) != BR_DEFENDER) {
                moves++;
            }
        }
        if (!is_camp_idx(pos)) {
            if (moves == 0) {
                if (pr == 13) score -= 28.0;
                else if (pr == 12) score -= 20.0;
                else if (pr >= 11) score -= 8.0;
                else score -= 4.0;
            } else if (adj_empty_camps == 0) {
                if (pr == 13 && opp_has_zha) score -= 5.0;
                else if (pr == 12 && (opp_has_zha || opp_has_si)) score -= 3.5;
                if (moves == 1 && only_empty_np >= 0 && (pr == 13 || pr == 12)) {
                    bool has_nemesis = (pr == 13) ? opp_has_zha : (opp_has_zha || opp_has_si);
                    if (has_nemesis) {
                        int onward = 0;
                        const CellNeighbors& nb_on = nb_of(only_empty_np);
                        for (int j = 0; j < nb_on.count; ++j) {
                            int np2 = nb_on.neighbors[j];
                            if (np2 == pos) continue;
                            if (!st.occupied[np2] ||
                                (st.revealed[np2] && st.color[np2] == opp && !is_camp_idx(np2) &&
                                 battle_res(pr, st.rank[np2]) != BR_DEFENDER)) {
                                onward++;
                            }
                        }
                        if (onward == 0) {
                            score -= (pr == 13) ? 16.0 : 12.0;
                        } else if (!is_rail_idx(static_cast<uint8_t>(only_empty_np)) && onward == 1) {
                            score -= (pr == 13) ? 10.0 : 8.0;
                        }
                    }
                }
            }
            if (!w.use_dynamic_bomb && opp_rev_zha) {
                if (pr == 13) score -= 10.0;
                else if (pr == 12) score -= 7.0;
            }
        }
        my_mobility += moves;
        if (is_rail_idx(pos)) my_mobility += 1;
    }
    for (int pos : rev_opp) {
        int pr = st.rank[pos];
        if (pr == 21 || pr == 22) continue;
        int moves = 0, adj_empty_camps = 0, only_empty_np = -1;
        const CellNeighbors& nb = nb_of(pos);
        for (int k = 0; k < nb.count; ++k) {
            int np = nb.neighbors[k];
            if (!st.occupied[np]) {
                moves++;
                only_empty_np = np;
                if (is_camp_idx(np)) adj_empty_camps++;
            } else if (st.revealed[np] && st.color[np] == my && !is_camp_idx(np) &&
                       battle_res(pr, st.rank[np]) != BR_DEFENDER) {
                moves++;
            }
        }
        if (!is_camp_idx(pos)) {
            if (moves == 0) {
                if (pr == 13) score += 28.0;
                else if (pr == 12) score += 20.0;
                else if (pr >= 11) score += 8.0;
                else score += 4.0;
            } else if (adj_empty_camps == 0) {
                if (pr == 13 && my_has_zha) score += 5.0;
                else if (pr == 12 && (my_has_zha || my_has_si)) score += 3.5;
                if (moves == 1 && only_empty_np >= 0 && (pr == 13 || pr == 12)) {
                    bool has_nemesis = (pr == 13) ? my_has_zha : (my_has_zha || my_has_si);
                    if (has_nemesis) {
                        int onward = 0;
                        const CellNeighbors& nb_on = nb_of(only_empty_np);
                        for (int j = 0; j < nb_on.count; ++j) {
                            int np2 = nb_on.neighbors[j];
                            if (np2 == pos) continue;
                            if (!st.occupied[np2] ||
                                (st.revealed[np2] && st.color[np2] == my && !is_camp_idx(np2) &&
                                 battle_res(pr, st.rank[np2]) != BR_DEFENDER)) {
                                onward++;
                            }
                        }
                        if (onward == 0) {
                            score += (pr == 13) ? 16.0 : 12.0;
                        } else if (!is_rail_idx(static_cast<uint8_t>(only_empty_np)) && onward == 1) {
                            score += (pr == 13) ? 10.0 : 8.0;
                        }
                    }
                }
            }
            if (!w.use_dynamic_bomb && my_rev_zha) {
                if (pr == 13) score += 10.0;
                else if (pr == 12) score += 7.0;
            }
        }
        opp_mobility += moves;
        if (is_rail_idx(pos)) opp_mobility += 1;
    }
    score += 0.5 * (my_mobility - opp_mobility);

    // 5.1 军旗暴露
    auto can_take_flag = [&](int flag_color, int attacker_rank) -> bool {
        if (attacker_rank == 21) return false;
        if (st.flag_gong_only && attacker_rank != 5) return false;
        if (st.flag_needs_mines_cleared) {
            int mines_left = RANK_COMP[R_LEI] - st.dead_count[flag_color][R_LEI];
            if (mines_left > 0) return false;
        }
        return true;
    };

    int my_flag = -1, opp_flag = -1;
    for (int p : rev_mine) if (st.rank[p] == 22) { my_flag = p; break; }
    for (int p : rev_opp) if (st.rank[p] == 22) { opp_flag = p; break; }

    if (my_flag >= 0) {
        bool threatened = false;
        for (int ap : rev_opp) {
            bool adj = false;
            const CellNeighbors& anb = nb_of(ap);
            for (int k = 0; k < anb.count; ++k) if (anb.neighbors[k] == my_flag) { adj = true; break; }
            if (adj && can_take_flag(my, st.rank[ap])) { threatened = true; break; }
        }
        if (threatened) score -= w.flag_exposed * 1.5;
    }
    if (opp_flag >= 0) {
        bool threatened = false;
        for (int ap : rev_mine) {
            bool adj = false;
            const CellNeighbors& anb = nb_of(ap);
            for (int k = 0; k < anb.count; ++k) if (anb.neighbors[k] == opp_flag) { adj = true; break; }
            if (adj && can_take_flag(opp, st.rank[ap])) { threatened = true; break; }
        }
        if (threatened) score += w.flag_exposed * 1.5;
    }

    // 5.1.1 地雷护旗
    if (w.mine_flag_guard_bonus > 0.0) {
        if (my_flag >= 0) {
            const CellNeighbors& nb = nb_of(my_flag);
            int guards = 0;
            for (int k = 0; k < nb.count; ++k) {
                int np = nb.neighbors[k];
                if (st.occupied[np] && st.revealed[np] && st.color[np] == my && st.rank[np] == 21) guards++;
            }
            // 等价写法：遍历己方明地雷，判断是否在旗的邻域
            score += w.mine_flag_guard_bonus * guards;
        }
        if (opp_flag >= 0) {
            const CellNeighbors& nb = nb_of(opp_flag);
            int guards = 0;
            for (int k = 0; k < nb.count; ++k) {
                int np = nb.neighbors[k];
                if (st.occupied[np] && st.revealed[np] && st.color[np] == opp && st.rank[np] == 21) guards++;
            }
            score -= w.mine_flag_guard_bonus * guards;
        }
    }

    // 5.2 公路+铁路吃子威胁与后手火力护航 (与 Python eval_expert.py 逐位对齐)
    auto eval_capture_gain = [&](int atk_pos, int atk_rank, double atk_v,
                                 int def_pos, int def_color, int def_rank,
                                 const double* def_pv) -> double {
        int res = battle_res(atk_rank, def_rank);
        double v = def_pv[def_rank];
        if (res == BR_ATTACKER) {
            bool has_sup = false;
            double best_trade_v = -1.0;
            const CellNeighbors& dnb = nb_of(def_pos);
            for (int k = 0; k < dnb.count; ++k) {
                int gp = dnb.neighbors[k];
                if (gp == atk_pos) continue;
                if (!st.occupied[gp] || !st.revealed[gp] || st.color[gp] != def_color) continue;
                int gr = st.rank[gp];
                if (gr == 21 || gr == 22) continue;  // 地雷/军旗不可移动反吃
                if (gr != 20 && atk_rank != 20 && gr > atk_rank) {
                    has_sup = true;
                    break;
                }
                if (gr == 20 || gr == atk_rank) {
                    double gv = def_pv[gr];
                    if (best_trade_v < 0.0 || gv < best_trade_v) best_trade_v = gv;
                }
            }
            if (has_sup) {
                double net = v - atk_v;
                return (net > 0.0) ? (net * 0.5) : 0.0;
            }
            if (best_trade_v >= 0.0) {
                double net = v + best_trade_v - atk_v;
                return (net > 0.0) ? (std::min(v, net) * 0.7) : 0.0;
            }
            return v;
        }
        if (res == BR_BOTH) {
            if (v > atk_v) return (v - atk_v) + v * 0.25;
            if (v == atk_v) return v * 0.35;
            if (is_camp_idx(atk_pos)) return v * 0.40;
            return 0.0;
        }
        return 0.0;
    };

    auto scan_attacker_per_victim = [&](int pos, int atk_rank, double atk_v, double coef,
                                        int target_color, const double* def_pv,
                                        double* victim_max) {
        auto consider = [&](int np) {
            if (is_camp_idx(np)) return;
            if (!st.occupied[np] || !st.revealed[np] || st.color[np] != target_color) return;
            int dr = st.rank[np];
            if (dr == 22) return;
            double val = coef * eval_capture_gain(pos, atk_rank, atk_v, np, target_color, dr, def_pv);
            if (val > victim_max[np]) victim_max[np] = val;
        };
        const CellNeighbors& nb = nb_of(pos);
        for (int k = 0; k < nb.count; ++k) {
            int np = nb.neighbors[k];
            if (st.occupied[np]) consider(np);
        }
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
                    if (st.occupied[nxt]) {
                        consider(nxt);
                        break;
                    }
                    cr = nr;
                    cc = nc;
                }
            }
        }
    };

    double opp_threat_on_my[NUM_CELLS] = {};
    double my_attack_on_opp[NUM_CELLS] = {};
    for (int pos : rev_opp) {
        int er = st.rank[pos];
        if (er == 22 || er == 21) continue;
        double coef = is_camp_idx(pos) ? w.attack_camp : w.threat;
        scan_attacker_per_victim(pos, er, opv[er], coef, my, mpv, opp_threat_on_my);
    }
    for (int pos : rev_mine) {
        int mr = st.rank[pos];
        if (mr == 22 || mr == 21) continue;
        double coef = is_camp_idx(pos) ? w.attack_camp : w.attack;
        scan_attacker_per_victim(pos, mr, mpv[mr], coef, opp, opv, my_attack_on_opp);
    }
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (opp_threat_on_my[i] > 0.0) score -= opp_threat_on_my[i];
        if (my_attack_on_opp[i] > 0.0) score += my_attack_on_opp[i];
    }

    // 5.25 驻营炸弹/司令对营外暴露主帅（司令/军长）的两步出营闪击与铁路抽将封门威胁（纯公共态，与 Python 逐位一致）
    auto scan_camp_ambush = [&](int camp_pos, int atk_rank, int atk_color,
                                int def_color, double* victim_ambush) {
        const CellNeighbors& cnb = nb_of(camp_pos);
        uint64_t camp_nb_mask = 0;
        for (int k = 0; k < cnb.count; ++k) {
            camp_nb_mask |= (uint64_t{1} << cnb.neighbors[k]);
        }
        for (int k = 0; k < cnb.count; ++k) {
            int step_pos = cnb.neighbors[k];
            if (is_camp_idx(step_pos) || st.occupied[step_pos]) continue;

            const CellNeighbors& snb = nb_of(step_pos);
            for (int j = 0; j < snb.count; ++j) {
                int np = snb.neighbors[j];
                if (np == camp_pos || is_camp_idx(np) || ((camp_nb_mask >> np) & 1ULL)) continue;
                if (!st.occupied[np] || !st.revealed[np] || st.color[np] != def_color) continue;
                int vr = st.rank[np];
                if ((vr == 13 && atk_rank == 20) || (vr == 12 && (atk_rank == 20 || atk_rank == 13))) {
                    double pen = (vr == 13) ? 12.0 : 6.5;
                    if (pen > victim_ambush[np]) victim_ambush[np] = pen;
                }
            }

            if (is_rail_idx(static_cast<uint8_t>(step_pos))) {
                static const int drs[4] = {-1, 1, 0, 0};
                static const int dcs[4] = {0, 0, 1, -1};
                int sr = step_pos / COLS, sc = step_pos % COLS;
                for (int d = 0; d < 4; ++d) {
                    int cr = sr, cc = sc;
                    int friendly_blockers = 0;
                    while (true) {
                        int nr = cr + drs[d], nc = cc + dcs[d];
                        if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS) break;
                        int nxt = nr * COLS + nc;
                        if (!is_rail_idx(static_cast<uint8_t>(nxt))) break;
                        if (is_cross_blocked(static_cast<uint8_t>(cr * COLS + cc),
                                             static_cast<uint8_t>(nxt))) break;
                        if (st.occupied[nxt]) {
                            if (!st.revealed[nxt]) break;
                            if (st.color[nxt] == atk_color) {
                                int ork = st.rank[nxt];
                                if (friendly_blockers == 0 && ork != 21 && ork != 22) {
                                    friendly_blockers = 1;
                                    cr = nr;
                                    cc = nc;
                                    continue;
                                }
                                break;
                            }
                            if (!is_camp_idx(nxt) && !((camp_nb_mask >> nxt) & 1ULL)) {
                                int vr = st.rank[nxt];
                                if ((vr == 13 && atk_rank == 20) ||
                                    (vr == 12 && (atk_rank == 20 || atk_rank == 13))) {
                                    double base_pen = (vr == 13) ? 12.0 : 6.5;
                                    double pen = (friendly_blockers == 0) ? base_pen : (base_pen * 0.85);
                                    if (pen > victim_ambush[nxt]) victim_ambush[nxt] = pen;
                                }
                            }
                            break;
                        }
                        cr = nr;
                        cc = nc;
                    }
                }
            }
        }
    };

    double opp_ambush_on_my[NUM_CELLS] = {};
    double my_ambush_on_opp[NUM_CELLS] = {};
    for (int pos : rev_opp) {
        int er = st.rank[pos];
        if (is_camp_idx(pos) && (er == 20 || er == 13)) {
            scan_camp_ambush(pos, er, opp, my, opp_ambush_on_my);
        }
    }
    for (int pos : rev_mine) {
        int mr = st.rank[pos];
        if (is_camp_idx(pos) && (mr == 20 || mr == 13)) {
            scan_camp_ambush(pos, mr, my, opp, my_ambush_on_opp);
        }
    }
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (opp_ambush_on_my[i] > 0.0) score -= opp_ambush_on_my[i];
        if (my_ambush_on_opp[i] > 0.0) score += my_ambush_on_opp[i];
    }

    // 6. 死区势能
    if (w.fortress > 0 && (my_flag >= 0 || opp_flag >= 0)) {
        double fs_my = my_flag >= 0 ? fortress_score_cpp(st, seat) : 0.0;
        double fs_opp = opp_flag >= 0 ? fortress_score_cpp(st, 1 - seat) : 0.0;
        score += w.fortress * (fs_my - fs_opp);
    }

    // 6.05 纯明残局合围困毙 + 敌旗暴露后中残局提前工兵破阵护航（与 Python 逐位一致）
    const bool run_part_a = (st.hidden_count == 0);
    const bool run_part_b_my = (st.hidden_count == 0) || (st.hidden_count <= 24 && opp_flag >= 0);
    const bool run_part_b_opp = (st.hidden_count == 0) || (st.hidden_count <= 24 && my_flag >= 0);
    if (run_part_a || run_part_b_my || run_part_b_opp) {
        uint64_t occ_mask = 0;
        for (int i = 0; i < NUM_CELLS; ++i) {
            if (st.occupied[i]) occ_mask |= (uint64_t{1} << i);
        }

        auto reachable_ray_mask = [&](int src_idx, int ignore_idx) -> uint64_t {
            uint64_t mask = 0;
            const CellNeighbors& nb = nb_of(src_idx);
            for (int k = 0; k < nb.count; ++k) {
                mask |= (uint64_t{1} << nb.neighbors[k]);
            }
            if (is_rail_idx(static_cast<uint8_t>(src_idx))) {
                static const int drs[4] = {-1, 1, 0, 0};
                static const int dcs[4] = {0, 0, 1, -1};
                int sr = src_idx / COLS, sc = src_idx % COLS;
                for (int d = 0; d < 4; ++d) {
                    int cr = sr, cc = sc;
                    while (true) {
                        int nr = cr + drs[d], nc = cc + dcs[d];
                        if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS) break;
                        int nidx = nr * COLS + nc;
                        if (!is_rail_idx(static_cast<uint8_t>(nidx))) break;
                        if (is_cross_blocked(static_cast<uint8_t>(cr * COLS + cc),
                                             static_cast<uint8_t>(nidx))) break;
                        mask |= (uint64_t{1} << nidx);
                        if ((occ_mask & (uint64_t{1} << nidx)) && nidx != ignore_idx) break;
                        cr = nr;
                        cc = nc;
                    }
                }
            }
            return mask;
        };

        auto eval_side_conversion = [&](const std::vector<int>& atk_rev,
                                        const std::vector<int>& def_rev,
                                        int def_flag_idx,
                                        bool allow_part_a,
                                        double part_b_scale) -> double {
            int atk_c[NUM_CELLS], atk_r[NUM_CELLS], n_atk = 0;
            int def_c[NUM_CELLS], def_r[NUM_CELLS], n_def = 0;
            for (int idx : atk_rev) {
                int rk = st.rank[idx];
                if (rk != 21 && rk != 22 && n_atk < NUM_CELLS) { atk_c[n_atk] = idx; atk_r[n_atk] = rk; n_atk++; }
            }
            for (int idx : def_rev) {
                int rk = st.rank[idx];
                if (rk != 21 && rk != 22 && n_def < NUM_CELLS) { def_c[n_def] = idx; def_r[n_def] = rk; n_def++; }
            }
            if (n_atk == 0) return 0.0;
            double total = 0.0;

            // A. 2v1 围杀与 (m+1)v m 兑子降维势能（仅纯明残局激活）
            if (allow_part_a && n_def >= 1 && n_def <= 3 && n_atk >= 2) {
                int def_max_rk = 0;
                for (int i = 0; i < n_def; ++i) {
                    if (def_r[i] != 20 && def_r[i] > def_max_rk) def_max_rk = def_r[i];
                }
                int atk_reducible = 0;
                for (int i = 0; i < n_atk; ++i) {
                    if (atk_r[i] == 20 || atk_r[i] >= def_max_rk) atk_reducible++;
                }
                if (atk_reducible >= n_def + 1) {
                    if (n_def == 1) total += 30.0;
                    else if (n_def == 2) total += 12.0;
                    else total += 4.0;
                }

                int best_t_idx = -1, best_t_rk = -1;
                int best_h[NUM_CELLS], n_best_h = 0;
                int cur_h[NUM_CELLS];
                for (int i = 0; i < n_def; ++i) {
                    int t_idx = def_c[i], t_rk = def_r[i];
                    int nh = 0;
                    for (int j = 0; j < n_atk; ++j) {
                        if (atk_r[j] == 20 || t_rk == 20 || atk_r[j] >= t_rk) {
                            cur_h[nh++] = atk_c[j];
                        }
                    }
                    if (nh >= 2 && t_rk > best_t_rk) {
                        best_t_idx = t_idx;
                        best_t_rk = t_rk;
                        n_best_h = nh;
                        for (int k = 0; k < nh; ++k) best_h[k] = cur_h[k];
                    }
                }

                if (best_t_idx >= 0) {
                    int tr = best_t_idx / COLS, tc = best_t_idx % COLS;
                    int d1 = 999, d2 = 999;
                    int hub_idx = (tr < 6) ? 17 : 42;
                    bool has_hub = false;
                    uint64_t threat_mask = 0;
                    for (int k = 0; k < n_best_h; ++k) {
                        int h_idx = best_h[k];
                        if (h_idx == hub_idx) has_hub = true;
                        int dist = std::abs(h_idx / COLS - tr) + std::abs(h_idx % COLS - tc);
                        if (dist < d1) { d2 = d1; d1 = dist; }
                        else if (dist < d2) { d2 = dist; }
                        threat_mask |= reachable_ray_mask(h_idx, best_t_idx);
                    }
                    double conv_pts = std::max(0, 14 - (d1 + d2)) * 0.85;
                    double hub_pts = has_hub ? 7.0 : 0.0;

                    uint64_t esc_mask = reachable_ray_mask(best_t_idx, -1) & (~occ_mask);
                    int safe_esc_w = 0;
                    for (int sq = 0; sq < NUM_CELLS; ++sq) {
                        if (!(esc_mask & (uint64_t{1} << sq))) continue;
                        if (is_camp_idx(static_cast<uint8_t>(sq))) safe_esc_w += 2;
                        else if (!(threat_mask & (uint64_t{1} << sq))) safe_esc_w += 1;
                    }
                    double trap_pts = std::max(0, 12 - safe_esc_w) * 1.4;
                    double sc_mult = (n_def == 1) ? 1.0 : ((n_def == 2) ? 0.65 : 0.35);
                    total += sc_mult * (conv_pts + hub_pts + trap_pts);
                }

                // A3. 单猎手卡口逼兑与零空位闷杀（与 Python eval_expert.py 逐位一致）
                double best_pin_pts = 0.0;
                for (int i = 0; i < n_def; ++i) {
                    int t_idx = def_c[i], t_rk = def_r[i];
                    if (t_rk == 20 || is_camp_idx(static_cast<uint8_t>(t_idx))) continue;
                    int nh1 = 0, h_idx = -1;
                    for (int j = 0; j < n_atk; ++j) {
                        if (atk_r[j] == 20 || atk_r[j] >= t_rk) {
                            h_idx = atk_c[j];
                            nh1++;
                        }
                    }
                    if (nh1 != 1) continue;
                    int rem_atk_max = 0;
                    bool rem_atk_has_gong = false;
                    for (int j = 0; j < n_atk; ++j) {
                        if (atk_c[j] == h_idx) continue;
                        if (atk_r[j] == 5) rem_atk_has_gong = true;
                        if (atk_r[j] != 20 && atk_r[j] > rem_atk_max) {
                            rem_atk_max = atk_r[j];
                        }
                    }
                    bool can_convert_after = ((n_atk >= 3 && n_atk >= n_def + 1) || rem_atk_has_gong);
                    if (!can_convert_after) continue;
                    int rem_def_max = 0;
                    bool rem_def_zha = false;
                    for (int j = 0; j < n_def; ++j) {
                        if (def_c[j] == t_idx) continue;
                        if (def_r[j] == 20) rem_def_zha = true;
                        else if (def_r[j] > rem_def_max) rem_def_max = def_r[j];
                    }
                    if (rem_def_zha || (!rem_atk_has_gong && rem_atk_max <= rem_def_max)) continue;
                    uint64_t t_esc = reachable_ray_mask(t_idx, -1) & (~occ_mask);
                    if (t_esc == 0ULL) {
                        if (reachable_ray_mask(h_idx, t_idx) & (uint64_t{1} << t_idx)) {
                            if (34.0 > best_pin_pts) best_pin_pts = 34.0;
                        }
                    } else if ((t_esc & (t_esc - 1ULL)) == 0ULL) {
                        int only_sq = 0;
                        uint64_t tmp_m = t_esc;
                        while ((tmp_m & 1ULL) == 0ULL) { tmp_m >>= 1; ++only_sq; }
                        if (!is_camp_idx(static_cast<uint8_t>(only_sq))) {
                            uint64_t h_reach = reachable_ray_mask(h_idx, -1);
                            int dist_h = std::abs(h_idx / COLS - only_sq / COLS) + std::abs(h_idx % COLS - only_sq % COLS);
                            double p_pts = ((h_reach & (uint64_t{1} << only_sq)) ? 6.0 : 0.0) + std::max(0, 8 - dist_h) * 0.8;
                            if (p_pts > best_pin_pts) best_pin_pts = p_pts;
                        }
                    }
                }
                total += best_pin_pts;

                // A4. 3v2 双营堡垒枢纽断联与全盘零安全路挤迫 (严守 30.0 > 12.0 + 5.5 + 8.0 单调降维性，与 Python 0.0 逐位一致)
                if (n_def == 2 && n_atk >= 3 && atk_reducible >= 2) {
                    int def_in_camps = 0;
                    for (int i = 0; i < n_def; ++i) {
                        if (is_camp_idx(static_cast<uint8_t>(def_c[i]))) def_in_camps++;
                    }
                    uint64_t atk_occ_mask = 0ULL;
                    for (int j = 0; j < n_atk; ++j) {
                        atk_occ_mask |= (uint64_t{1} << atk_c[j]);
                    }
                    uint64_t locked_camp_mask = 0ULL;
                    int joint_safe_w = 0;
                    for (int i = 0; i < n_def; ++i) {
                        int d_idx = def_c[i], d_rk = def_r[i];
                        if (def_in_camps == 2 && is_camp_idx(static_cast<uint8_t>(d_idx))) {
                            const CellNeighbors& dnb = nb_of(d_idx);
                            for (int k = 0; k < dnb.count; ++k) {
                                int c_nb = dnb.neighbors[k];
                                if (is_camp_idx(static_cast<uint8_t>(c_nb)) &&
                                    (atk_occ_mask & (uint64_t{1} << c_nb))) {
                                    locked_camp_mask |= (uint64_t{1} << c_nb);
                                }
                            }
                        }
                        uint64_t kill_mask = 0ULL;
                        for (int j = 0; j < n_atk; ++j) {
                            if (atk_r[j] == 20 || d_rk == 20 || atk_r[j] >= d_rk) {
                                kill_mask |= reachable_ray_mask(atk_c[j], d_idx);
                            }
                        }
                        uint64_t d_esc = reachable_ray_mask(d_idx, -1) & (~occ_mask);
                        for (int sq = 0; sq < NUM_CELLS; ++sq) {
                            if (!(d_esc & (uint64_t{1} << sq))) continue;
                            if (is_camp_idx(static_cast<uint8_t>(sq))) joint_safe_w += 2;
                            else if (!(kill_mask & (uint64_t{1} << sq))) joint_safe_w += 1;
                        }
                    }
                    int n_locked = 0;
                    uint64_t tmp_lk = locked_camp_mask;
                    while (tmp_lk != 0ULL) { tmp_lk &= (tmp_lk - 1ULL); ++n_locked; }
                    if (n_locked > 2) n_locked = 2;
                    double camp_lock_pts = n_locked * 5.5;
                    double joint_sq_pts = (joint_safe_w == 0) ? 8.0 : ((joint_safe_w <= 2 && def_in_camps == 2) ? 3.5 : 0.0);
                    total += camp_lock_pts + joint_sq_pts;
                }
            }

            // B. 工兵排雷/扛旗护航、护雷守军驱离压迫与直达通道势能
            int gongs[4], n_gongs = 0;
            for (int i = 0; i < n_atk; ++i) {
                if (atk_r[i] == 5 && n_gongs < 4) gongs[n_gongs++] = atk_c[i];
            }
            if (part_b_scale > 0.0 && n_gongs > 0) {
                int objs[4], n_objs = 0;
                for (int idx : def_rev) {
                    if (st.rank[idx] == 21 && n_objs < 4) objs[n_objs++] = idx;
                }
                if (n_objs == 0 && def_flag_idx >= 0) {
                    objs[n_objs++] = def_flag_idx;
                }
                if (n_objs > 0) {
                    double part_b = 0.0;
                    uint64_t obj_adj_mask = 0;
                    for (int j = 0; j < n_objs; ++j) {
                        const CellNeighbors& onb = nb_of(objs[j]);
                        for (int k = 0; k < onb.count; ++k) {
                            obj_adj_mask |= (uint64_t{1} << onb.neighbors[k]);
                        }
                    }
                    int min_g = 999;
                    for (int i = 0; i < n_gongs; ++i) {
                        int gr = gongs[i] / COLS, gc = gongs[i] % COLS;
                        for (int j = 0; j < n_objs; ++j) {
                            int d_go = std::abs(gr - objs[j] / COLS) + std::abs(gc - objs[j] % COLS);
                            if (d_go < min_g) min_g = d_go;
                        }
                    }
                    part_b += std::max(0, 12 - min_g) * 0.65;

                    int best_e_idx = -1, best_e_rk = -1;
                    for (int i = 0; i < n_atk; ++i) {
                        if (atk_r[i] == 5) continue;
                        int eff_rk = (atk_r[i] == 20) ? 14 : atk_r[i];
                        if (eff_rk > best_e_rk) {
                            best_e_rk = eff_rk;
                            best_e_idx = atk_c[i];
                        }
                    }
                    if (best_e_idx >= 0) {
                        int er = best_e_idx / COLS, ec = best_e_idx % COLS;
                        int min_e = 999;
                        for (int j = 0; j < n_objs; ++j) {
                            int d_eo = std::abs(er - objs[j] / COLS) + std::abs(ec - objs[j] % COLS);
                            if (d_eo < min_e) min_e = d_eo;
                        }
                        part_b += std::max(0, 10 - min_e) * 0.55;
                    }

                    // B2. 护雷/护旗敌方守军驱离压迫与清障收益
                    int guard_cnt = 0, top_guard_idx = -1, top_guard_rk = -1;
                    uint64_t def_threat_mask = 0;
                    for (int i = 0; i < n_def; ++i) {
                        int dc_idx = def_c[i], dc_rk = def_r[i];
                        def_threat_mask |= reachable_ray_mask(dc_idx, -1);
                        if (obj_adj_mask & (uint64_t{1} << dc_idx)) {
                            guard_cnt++;
                            if (dc_rk > top_guard_rk) {
                                top_guard_rk = dc_rk;
                                top_guard_idx = dc_idx;
                            }
                        }
                    }
                    part_b += std::max(0, 3 - guard_cnt) * 2.2;
                    if (top_guard_idx >= 0) {
                        int tgr = top_guard_idx / COLS, tgc = top_guard_idx % COLS;
                        int min_c = 999;
                        for (int i = 0; i < n_atk; ++i) {
                            if (atk_r[i] == 5) continue;
                            if (atk_r[i] == 20 || top_guard_rk == 20 || atk_r[i] >= top_guard_rk) {
                                int d_cg = std::abs(atk_c[i] / COLS - tgr) + std::abs(atk_c[i] % COLS - tgc);
                                if (d_cg < min_c) min_c = d_cg;
                            }
                        }
                        if (min_c < 999) {
                            part_b += std::max(0, 8 - min_c) * 0.70;
                        }
                    }

                    // B3. 工兵无阻直达敌雷/敌旗安全通道检测
                    double gong_strike = 0.0;
                    for (int i = 0; i < n_gongs; ++i) {
                        uint64_t g_reach = reachable_ray_mask(gongs[i], -1);
                        for (int j = 0; j < n_objs; ++j) {
                            if (g_reach & (uint64_t{1} << objs[j])) {
                                double pt = (def_threat_mask & (uint64_t{1} << objs[j])) ? 1.5 : 5.5;
                                if (pt > gong_strike) gong_strike = pt;
                            }
                        }
                    }
                    part_b += gong_strike;
                    total += part_b_scale * part_b;
                }
            }
            return total;
        };

        double my_b_scale = (st.hidden_count == 0) ? 1.0 : (run_part_b_my ? 0.60 : 0.0);
        double opp_b_scale = (st.hidden_count == 0) ? 1.0 : (run_part_b_opp ? 0.60 : 0.0);
        score += eval_side_conversion(rev_mine, rev_opp, opp_flag, run_part_a, my_b_scale)
                 - eval_side_conversion(rev_opp, rev_mine, my_flag, run_part_a, opp_b_scale);
    }

    // 6.06 尾盘少暗子（1<=hidden<=4）重兵护航抢点与多子纯明（hidden==0, n_def>=4）前压清剿势能（全二进制定点系数 0.5，与 Python 0.0 逐位一致）
    if (st.hidden_count <= 4) {
        int hid_cells[4], n_hid = 0;
        for (int i = 0; i < NUM_CELLS; ++i) {
            if (st.occupied[i] && !st.revealed[i] && n_hid < 4) {
                hid_cells[n_hid++] = i;
            }
        }
        auto eval_late_heavy_push = [&](const std::vector<int>& atk_rev,
                                        const std::vector<int>& def_rev,
                                        int def_clr) -> double {
            int atk_c[NUM_CELLS], atk_r[NUM_CELLS], n_atk = 0;
            int def_c[NUM_CELLS], def_r[NUM_CELLS], n_def = 0;
            for (int idx : atk_rev) {
                int rk = st.rank[idx];
                if (rk != 21 && rk != 22 && n_atk < NUM_CELLS) { atk_c[n_atk] = idx; atk_r[n_atk] = rk; n_atk++; }
            }
            for (int idx : def_rev) {
                int rk = st.rank[idx];
                if (rk != 21 && rk != 22 && n_def < NUM_CELLS) { def_c[n_def] = idx; def_r[n_def] = rk; n_def++; }
            }
            if (n_atk < 2 || (st.hidden_count == 0 && n_def <= 3)) return 0.0;
            int atk_max_rk = 0, def_max_rk = 0;
            for (int i = 0; i < n_atk; ++i) if (atk_r[i] != 20 && atk_r[i] > atk_max_rk) atk_max_rk = atk_r[i];
            for (int i = 0; i < n_def; ++i) if (def_r[i] != 20 && def_r[i] > def_max_rk) def_max_rk = def_r[i];
            if (atk_max_rk <= def_max_rk) return 0.0;

            int targets[NUM_CELLS], n_tgt = 0;
            if (st.hidden_count > 0) {
                int def_unrev_zha = RANK_COMP[R_ZHA] - st.dead_count[def_clr][R_ZHA] - st.revealed_count[def_clr][R_ZHA];
                if (def_unrev_zha > 0) return 0.0;
                for (int i = 0; i < n_hid; ++i) targets[n_tgt++] = hid_cells[i];
            } else {
                for (int i = 0; i < n_def; ++i) {
                    if (def_r[i] == def_max_rk) targets[n_tgt++] = def_c[i];
                }
                if (n_tgt == 0) {
                    for (int i = 0; i < n_def; ++i) targets[n_tgt++] = def_c[i];
                }
            }
            if (n_tgt == 0) return 0.0;

            int d1 = 999, d2 = 999, cnt_h = 0;
            for (int i = 0; i < n_atk; ++i) {
                if (atk_r[i] == 20 || atk_r[i] < def_max_rk) continue;
                int ar = atk_c[i] / COLS, ac = atk_c[i] % COLS;
                int md = 999;
                for (int j = 0; j < n_tgt; ++j) {
                    int dist = std::abs(ar - targets[j] / COLS) + std::abs(ac - targets[j] % COLS);
                    if (dist < md) md = dist;
                }
                cnt_h++;
                if (md < d1) { d2 = d1; d1 = md; }
                else if (md < d2) { d2 = md; }
            }
            if (cnt_h == 0) return 0.0;
            if (cnt_h == 1) return std::max(0, 7 - d1) * 0.5;
            return std::max(0, 14 - (d1 + d2)) * 0.5;
        };
        score += eval_late_heavy_push(rev_mine, rev_opp, opp) - eval_late_heavy_push(rev_opp, rev_mine, my);
    }

    // 6.1 残局进攻方工兵期权与和棋死锁折现（与 Python 逐位对齐）
    if (st.ply > 60 && score != 0.0) {
        int lead_gong = (score > 0.0) ? my_cnt[R_GONG] : opp_cnt[R_GONG];
        if (lead_gong <= 1) {
            int trail_clr = (score > 0.0) ? opp : my;
            int trail_mines = 0;
            for (int i = 0; i < NUM_CELLS; ++i) {
                if (st.occupied[i] && st.revealed[i] && st.rank[i] == 21 && st.color[i] == trail_clr) {
                    trail_mines++;
                }
            }
            if (trail_mines > 0) {
                if (lead_gong == 0) {
                    score *= 0.75;
                } else {
                    int lead_rev_gong = (score > 0.0) ? my_rev_gong_cnt : opp_rev_gong_cnt;
                    double damp = (lead_rev_gong == 0)
                                      ? std::min(std::abs(score) * 0.16, 48.0)
                                      : std::min(std::abs(score) * 0.06, 15.0);
                    score = (score > 0.0) ? (score - damp) : (score + damp);
                }
            }
        }
    }

    // 6.2 无吃子限步时钟连续平滑衰减（与 Python 逐位一致）
    if (st.no_capture_draw_plies > 0) {
        int start_q = std::max(10, (st.no_capture_draw_plies * 7) / 10);
        if (st.quiet > start_q) {
            int span = std::max(1, st.no_capture_draw_plies - start_q);
            double u = std::min(1.0, static_cast<double>(st.quiet - start_q) / span);
            score *= std::max(0.25, 1.0 - 0.75 * u * u);
        }
    }

    // 7. 暗子时差
    int my_active = 0, opp_active = 0;
    for (int p : rev_mine) if (st.rank[p] != 21 && st.rank[p] != 22) my_active++;
    for (int p : rev_opp) if (st.rank[p] != 21 && st.rank[p] != 22) opp_active++;
    score += w.hidden_tempo * (my_active - opp_active);

    // 8. 嵌入式超轻量 NNUE 残差融合（默认 nnue_weight==0.0 零开销跳过）
    if (w.nnue_weight != 0.0 && has_global_nnue()) {
        double nnue_delta = eval_nnue_expert_state(st, seat);
        if (st.no_capture_draw_plies > 0) {
            int start_q = std::max(10, (st.no_capture_draw_plies * 7) / 10);
            if (st.quiet > start_q) {
                int span = std::max(1, st.no_capture_draw_plies - start_q);
                double u = std::min(1.0, static_cast<double>(st.quiet - start_q) / span);
                nnue_delta *= std::max(0.25, 1.0 - 0.75 * u * u);
            }
        }
        score += w.nnue_weight * nnue_delta;
    }

    return score;
}

}  // namespace junqi
