#pragma once
// P1 + P4：纯明棋无夺旗残局（1v1 / 2v1）精确逆推残局库（Retrograde Endgame Tablebase）。
//
// 设计原则：
// 1. 严格仅在 hidden_count == 0（100% 公开完全信息）、双方均永久失去扛旗可能、
//    且场上仅存无炸弹/无工兵的 1v1 或 2v1 机动子时触发；
// 2. 按当前盘面 60 位不可通行掩码（军旗 + 地雷格）与军衔相对大小关系，使用
//    Dial 桶式队列逆向归纳精确求解最短必胜步数 / 最长顽抗步数（DTM），并做线程安全 LRU 缓存；
// 3. 在 negamax 与 qsearch 中 O(1) 查表返回 ±(EXPERT_WIN_SCORE - (ply + dtm)) 或精确 0.0，
//    使 2v1 一步到位走最短困毙杀线，并让 3v2 搜索仅需算 2 层（兑子进入 2v1 必胜态）即可锁定胜局。

#include <cstdint>
#include <string>
#include "board.h"

namespace junqi {

struct EndgameTBProbeResult {
    bool hit{false};
    int outcome{0};   // +1: 当前行动方必胜, 0: 理论必和, -1: 当前行动方必败
    int dtm{0};       // 距离终局（immobilized）的精确半回合数
    double score{0.0};
};

// 探测当前局面是否命中精确 1v1 / 2v1 残局库（考虑 70 步无吃子时钟约束）。
bool probe_endgame_tb(const JunqiBoard& b, double* out_score, EndgameTBProbeResult* detail = nullptr);

// Python 紧凑 blob 桥接入口（保证 Python 与 C++ 搜索逐位一致）。
EndgameTBProbeResult probe_endgame_tb_blob(const std::string& blob);

}  // namespace junqi
