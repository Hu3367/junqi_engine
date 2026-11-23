#include "zobrist.h"
#include "board.h"
#include "eval_expert.h"

namespace junqi {

const ZobristTable& ZobristTable::instance() {
    static ZobristTable s_inst;
    return s_inst;
}

uint64_t ZobristTable::piece_key(uint8_t pos, Color c, Rank r, bool revealed) const {
    int c_idx = (c == Color::RED) ? 0 : 1;
    int r_idx = static_cast<int>(r);
    int rev_idx = revealed ? 1 : 0;
    return get_expert_zobrist_data().piece[pos][c_idx][r_idx][rev_idx];
}

uint64_t ZobristTable::turn_key(uint8_t turn) const {
    return get_expert_zobrist_data().turn[turn & 1];
}

uint64_t ZobristTable::seat_color_key(Color seat0, Color seat1) const {
    const auto& seat_keys = get_expert_zobrist_data().seat;
    if (seat0 == Color::NONE && seat1 == Color::NONE) return seat_keys[0];
    if (seat0 == Color::RED && seat1 == Color::BLUE) return seat_keys[1];
    if (seat0 == Color::BLUE && seat1 == Color::RED) return seat_keys[2];
    return 0ULL;
}

uint64_t ZobristTable::pool_key(int c_idx, int rank_kind_idx, int count) const {
    return get_expert_zobrist_data().pool[c_idx][rank_kind_idx][count];
}

uint64_t compute_board_zobrist(const JunqiBoard& board) {
    const auto& zt = ZobristTable::instance();
    uint64_t h = 0;
    int rev_cnt[2][NUM_RANK_KINDS] = {};
    int dead_cnt[2][NUM_RANK_KINDS] = {};

    for (uint8_t pos = 0; pos < NUM_CELLS; ++pos) {
        const Piece& pc = board.cells[pos];
        if (pc.is_empty()) continue;
        if (pc.revealed) {
            h ^= zt.piece_key(pos, pc.color, pc.rank, true);
            int c_idx = (pc.color == Color::RED) ? 0 : (pc.color == Color::BLUE ? 1 : -1);
            int k_idx = rank_kind(static_cast<uint8_t>(pc.rank));
            if (c_idx >= 0 && k_idx >= 0) {
                rev_cnt[c_idx][k_idx]++;
            }
        } else {
            // 公共视野暗子占位：与 junqi/zobrist.py 的 PIECE_KEYS[(pos, "r", Rank.GONG, False)] 严格逐位对齐
            h ^= zt.piece_key(pos, Color::RED, Rank::GONG, false);
        }
    }

    for (const Piece& pc : board.dead) {
        int c_idx = (pc.color == Color::RED) ? 0 : (pc.color == Color::BLUE ? 1 : -1);
        int k_idx = rank_kind(static_cast<uint8_t>(pc.rank));
        if (c_idx >= 0 && k_idx >= 0) {
            dead_cnt[c_idx][k_idx]++;
        }
    }

    h ^= zt.turn_key(board.turn);
    h ^= zt.seat_color_key(board.seat_color[0], board.seat_color[1]);

    // 公开剩余暗子池指纹：根除不同明子阵亡但盘面相同时的 TT 置换表跨池碰撞
    for (int c_idx = 0; c_idx < 2; ++c_idx) {
        for (int k_idx = 0; k_idx < NUM_RANK_KINDS; ++k_idx) {
            int rem_cnt = RANK_COMP[k_idx] - rev_cnt[c_idx][k_idx] - dead_cnt[c_idx][k_idx];
            if (rem_cnt < 0) rem_cnt = 0;
            if (rem_cnt > RANK_COMP[k_idx]) rem_cnt = RANK_COMP[k_idx];
            h ^= zt.pool_key(c_idx, k_idx, rem_cnt);
        }
    }

    return h;
}

} // namespace junqi
