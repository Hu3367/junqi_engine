#pragma once

#include <cstdint>
#include "types.h"

namespace junqi {

struct ExpertZobristData {
    uint64_t piece[NUM_CELLS][2][23][2]; // [pos][color][rank_val][revealed]
    uint64_t turn[2];
    uint64_t seat[3];                    // (NONE,NONE), (RED,BLUE), (BLUE,RED)
    uint64_t pool[2][12][4];             // [color][R_SI..R_QI][remaining_cnt 0..3]
};

const ExpertZobristData& get_expert_zobrist_data();

class ZobristTable {
public:
    static const ZobristTable& instance();

    uint64_t piece_key(uint8_t pos, Color c, Rank r, bool revealed) const;
    uint64_t turn_key(uint8_t turn) const;
    uint64_t seat_color_key(Color seat0, Color seat1) const;
    uint64_t pool_key(int c_idx, int rank_kind_idx, int count) const;

private:
    ZobristTable() = default;
};

uint64_t compute_board_zobrist(const class JunqiBoard& board);

} // namespace junqi
