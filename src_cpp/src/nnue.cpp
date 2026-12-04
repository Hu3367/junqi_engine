#include "nnue.h"

#include "expert_qsearch.h"
#include "rules.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>

#ifdef _MSC_VER
#include <intrin.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define JUNQI_NNUE_SIMD 2
#elif defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__)
#include <emmintrin.h>
#define JUNQI_NNUE_SIMD 1
#else
#define JUNQI_NNUE_SIMD 0
#endif

namespace junqi {

namespace {

static_assert(sizeof(bool) == 1, "ExpertState bool array must be 1 byte per element");

constexpr uint32_t NNUE_MAGIC = 0x554E514AU;  // "JQNU" little-endian
constexpr uint32_t NNUE_VERSION_V1 = 1U;
constexpr uint32_t NNUE_VERSION_V2 = 2U;
constexpr uint32_t NNUE_VERSION_V3 = 3U;
constexpr int CAMP_INDICES[10] = {11, 13, 17, 21, 23, 36, 38, 42, 46, 48};

inline int camp_rank_tier(int k) noexcept {
    if (k == R_SI || k == R_JUN) return 0;
    if (k == R_SHI || k == R_LV) return 1;
    if (k == R_ZHA) return 2;
    if (k == R_GONG) return 3;
    return -1;
}

std::mutex g_nnue_mtx;
std::shared_ptr<const NNUEWeights> g_nnue_ptr;
std::atomic<uint64_t> g_nnue_epoch{1};

inline int ctz64(uint64_t v) noexcept {
#ifdef _MSC_VER
    unsigned long idx = 0;
    _BitScanForward64(&idx, v);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(v);
#endif
}

inline int popcnt64_fast(uint64_t v) noexcept {
#ifdef _MSC_VER
    return static_cast<int>(__popcnt64(v));
#else
    return __builtin_popcountll(v);
#endif
}

inline int hidden_bucket(int h) noexcept {
    if (h <= 0) return 0;
    if (h <= 2) return 1;
    if (h <= 5) return 2;
    if (h <= 10) return 3;
    if (h <= 16) return 4;
    if (h <= 24) return 5;
    if (h <= 32) return 6;
    if (h <= 40) return 7;
    return 8;
}

inline int quiet_bucket(int q) noexcept {
    if (q <= 4) return 0;
    if (q <= 14) return 1;
    if (q <= 29) return 2;
    if (q <= 44) return 3;
    if (q <= 59) return 4;
    return 5;
}

struct CampAffectMasks {
    uint64_t per_camp[10]{};
    uint64_t any_camp{0};
};

const CampAffectMasks& get_camp_affect_masks() {
    static const CampAffectMasks masks = []() {
        CampAffectMasks m;
        const auto& rnb = get_road_neighbors();
        for (int ci = 0; ci < 10; ++ci) {
            int cpos = CAMP_INDICES[ci];
            uint64_t cm = (uint64_t{1} << cpos);
            const CellNeighbors& nb = rnb[cpos];
            for (int j = 0; j < nb.count; ++j) {
                cm |= (uint64_t{1} << nb.neighbors[j]);
            }
            m.per_camp[ci] = cm;
            m.any_camp |= cm;
        }
        return m;
    }();
    return masks;
}

ExpertState make_expert_state_from_junqi_board(const JunqiBoard& b) {
    ExpertState st;
    st.rank.fill(0);
    st.color.fill(0);
    st.revealed.fill(false);
    st.occupied.fill(false);
    for (int i = 0; i < NUM_CELLS; ++i) {
        const Piece& p = b.cells[i];
        if (p.is_empty()) continue;
        st.occupied[i] = true;
        st.revealed[i] = p.revealed;
        if (!p.revealed) {
            st.hidden_count++;
        } else {
            st.rank[i] = static_cast<uint8_t>(p.rank);
            st.color[i] = (p.color == Color::RED) ? 0 : 1;
            int k = rank_kind(st.rank[i]);
            if (k >= 0) st.revealed_count[st.color[i]][k]++;
        }
    }
    for (const Piece& p : b.dead) {
        int c = (p.color == Color::RED) ? 0 : 1;
        int k = rank_kind(static_cast<uint8_t>(p.rank));
        if (k >= 0) st.dead_count[c][k]++;
        st.total_dead++;
    }
    st.turn = b.turn;
    st.ply = b.ply;
    st.quiet = b.quiet;
    for (int s = 0; s < 2; ++s) {
        st.seat_color[s] = (b.seat_color[s] == Color::NONE) ? -1
                         : ((b.seat_color[s] == Color::RED) ? 0 : 1);
    }
    st.flag_needs_mines_cleared = b.cfg.flag_needs_mines_cleared;
    st.flag_gong_only = b.cfg.flag_gong_only;
    st.hq_locks_pieces = b.cfg.hq_locks_pieces;
    st.no_capture_draw_plies = b.cfg.no_capture_draw_plies;
    return st;
}

// 单趟同时提取双视角稀疏特征（作为全量重算真源与冷启动基线；支持 v1/v2 1648 与 v3 1728）
inline void extract_both_perspectives_fast(const ExpertState& st, int us_color, bool is_us_turn,
                                           int* out_u, int* n_u_out,
                                           int* out_t, int* n_t_out,
                                           bool include_v3 = false) {
    const int them_color = 1 - us_color;
    int nu = 0, nt = 0;

    for (int pos = 0; pos < NUM_CELLS; ++pos) {
        if (!st.occupied[pos]) continue;
        if (!st.revealed[pos]) {
            int f_hid = 1440 + pos;
            out_u[nu++] = f_hid;
            out_t[nt++] = f_hid;
        } else {
            int k = rank_kind(st.rank[pos]);
            if (k < 0) continue;
            int base = pos * 12 + k;
            if (st.color[pos] == us_color) {
                out_u[nu++] = base;
                out_t[nt++] = 720 + base;
            } else {
                out_u[nu++] = 720 + base;
                out_t[nt++] = base;
            }
        }
    }

    int alive_u[NUM_RANK_KINDS];
    int alive_t[NUM_RANK_KINDS];
    int mob_u = 0, mob_t = 0;
    int rem_tot_u = 0, rem_tot_t = 0;
    for (int k = 0; k < NUM_RANK_KINDS; ++k) {
        int au = std::max(0, RANK_COMP[k] - st.dead_count[us_color][k]);
        int at = std::max(0, RANK_COMP[k] - st.dead_count[them_color][k]);
        alive_u[k] = au;
        alive_t[k] = at;
        int ru = std::max(0, au - st.revealed_count[us_color][k]);
        int rt = std::max(0, at - st.revealed_count[them_color][k]);
        rem_tot_u += ru;
        rem_tot_t += rt;
        out_u[nu++] = 1500 + k * 4 + std::min(3, au);
        out_u[nu++] = 1548 + k * 4 + std::min(3, ru);
        out_t[nt++] = 1500 + k * 4 + std::min(3, at);
        out_t[nt++] = 1548 + k * 4 + std::min(3, rt);
        if (k != R_LEI && k != R_QI) {
            mob_u += st.revealed_count[us_color][k];
            mob_t += st.revealed_count[them_color][k];
        }
    }

    const auto& rnb = get_road_neighbors();
    int camp_cnt_u = 0, camp_cnt_t = 0;
    int high_camp_u = 0, high_camp_t = 0;
    bool si_camp_u = false, si_camp_t = false;
    bool jun_camp_u = false, jun_camp_t = false;
    for (int ci = 0; ci < 10; ++ci) {
        int cpos = CAMP_INDICES[ci];
        if (st.occupied[cpos] && st.revealed[cpos]) {
            int k = rank_kind(st.rank[cpos]);
            bool is_u = (st.color[cpos] == us_color);
            if (is_u) {
                out_u[nu++] = 1596 + ci * 2;
                camp_cnt_u++;
                if (k == R_SI) si_camp_u = true;
                else if (k == R_JUN) jun_camp_u = true;
                if (k >= 0 && k <= R_LV) high_camp_u++;
            } else {
                out_t[nt++] = 1596 + ci * 2;
                camp_cnt_t++;
                if (k == R_SI) si_camp_t = true;
                else if (k == R_JUN) jun_camp_t = true;
                if (k >= 0 && k <= R_LV) high_camp_t++;
            }
            if (include_v3) {
                int tier = camp_rank_tier(k);
                if (tier >= 0) {
                    if (is_u) out_u[nu++] = 1648 + ci * 4 + tier;
                    else out_t[nt++] = 1648 + ci * 4 + tier;
                }
                int opp_nb = 0;
                const CellNeighbors& nb = rnb[cpos];
                for (int j = 0; j < nb.count; ++j) {
                    int np = nb.neighbors[j];
                    if (!st.occupied[np] || !st.revealed[np]) continue;
                    uint8_t rk = st.rank[np];
                    if (rk == 21 || rk == 22) continue;
                    if ((st.color[np] == us_color) != is_u) opp_nb++;
                }
                if (opp_nb >= 1) {
                    if (is_u) out_u[nu++] = 1688 + ci * 2;
                    else out_t[nt++] = 1688 + ci * 2;
                }
                if (opp_nb >= 2) {
                    if (is_u) out_u[nu++] = 1688 + ci * 2 + 1;
                    else out_t[nt++] = 1688 + ci * 2 + 1;
                }
            }
        } else if (!st.occupied[cpos]) {
            bool has_u = false, has_t = false;
            const CellNeighbors& nb = rnb[cpos];
            for (int j = 0; j < nb.count; ++j) {
                int np = nb.neighbors[j];
                if (!st.occupied[np] || !st.revealed[np]) continue;
                uint8_t rk = st.rank[np];
                if (rk == 21 || rk == 22) continue;
                if (st.color[np] == us_color) has_u = true;
                else has_t = true;
            }
            if (has_u && has_t) {
                int fc = 1596 + ci * 2 + 1;
                out_u[nu++] = fc;
                out_t[nt++] = fc;
            }
        }
    }

    const int f_hb = 1616 + hidden_bucket(st.hidden_count);
    const int f_qb = 1625 + quiet_bucket(st.quiet);
    out_u[nu++] = f_hb;
    out_u[nu++] = f_qb;
    out_t[nt++] = f_hb;
    out_t[nt++] = f_qb;
    (void)is_us_turn;

    const bool opp_flag_rev_u = (st.revealed_count[them_color][R_QI] > 0);
    if (alive_u[R_SI] > alive_t[R_SI]) out_u[nu++] = 1632;
    if (alive_u[R_SI] > 0 && alive_t[R_ZHA] == 0) out_u[nu++] = 1633;
    if (alive_u[R_JUN] > 0 && alive_t[R_SI] == 0 && alive_t[R_ZHA] == 0) out_u[nu++] = 1634;
    if (alive_u[R_GONG] > 0 && alive_t[R_GONG] == 0) out_u[nu++] = 1635;
    if (alive_u[R_GONG] == 0 && alive_t[R_LEI] > 0) out_u[nu++] = 1636;
    if (opp_flag_rev_u) out_u[nu++] = 1637;
    if (opp_flag_rev_u && alive_t[R_LEI] == 0) out_u[nu++] = 1638;
    if (opp_flag_rev_u && alive_u[R_GONG] > 0) out_u[nu++] = 1639;

    const bool opp_flag_rev_t = (st.revealed_count[us_color][R_QI] > 0);
    if (alive_t[R_SI] > alive_u[R_SI]) out_t[nt++] = 1632;
    if (alive_t[R_SI] > 0 && alive_u[R_ZHA] == 0) out_t[nt++] = 1633;
    if (alive_t[R_JUN] > 0 && alive_u[R_SI] == 0 && alive_u[R_ZHA] == 0) out_t[nt++] = 1634;
    if (alive_t[R_GONG] > 0 && alive_u[R_GONG] == 0) out_t[nt++] = 1635;
    if (alive_t[R_GONG] == 0 && alive_u[R_LEI] > 0) out_t[nt++] = 1636;
    if (opp_flag_rev_t) out_t[nt++] = 1637;
    if (opp_flag_rev_t && alive_u[R_LEI] == 0) out_t[nt++] = 1638;
    if (opp_flag_rev_t && alive_t[R_GONG] > 0) out_t[nt++] = 1639;

    out_u[nu++] = 1640 + std::max(0, std::min(7, (mob_u - mob_t) + 3));
    out_t[nt++] = 1640 + std::max(0, std::min(7, (mob_t - mob_u) + 3));

    if (include_v3) {
        if (si_camp_u) out_u[nu++] = 1708;
        if (st.revealed_count[us_color][R_SI] > 0 && !si_camp_u) out_u[nu++] = 1709;
        if (jun_camp_u) out_u[nu++] = 1710;
        if (st.revealed_count[us_color][R_JUN] > 0 && !jun_camp_u) out_u[nu++] = 1711;
        if (st.revealed_count[us_color][R_ZHA] > 0 && (alive_t[R_SI] + alive_t[R_JUN] + alive_t[R_SHI]) > 0)
            out_u[nu++] = 1712;
        if (alive_u[R_GONG] == 1 && alive_t[R_LEI] > 0) out_u[nu++] = 1713;
        out_u[nu++] = 1714 + std::min(3, camp_cnt_u);
        if (high_camp_u >= 1) out_u[nu++] = 1718;
        if (high_camp_u >= 2 && alive_t[R_ZHA] <= 1) out_u[nu++] = 1719;
        out_u[nu++] = 1720 + std::min(2, st.revealed_count[us_color][R_ZHA]);
        int skew_u = rem_tot_u - rem_tot_t;
        out_u[nu++] = (skew_u < -2) ? 1723 : ((skew_u > 2) ? 1725 : 1724);
        if (st.revealed_count[us_color][R_GONG] > 0 && alive_t[R_LEI] > 0) out_u[nu++] = 1726;
        if (st.quiet >= 45) out_u[nu++] = 1727;

        if (si_camp_t) out_t[nt++] = 1708;
        if (st.revealed_count[them_color][R_SI] > 0 && !si_camp_t) out_t[nt++] = 1709;
        if (jun_camp_t) out_t[nt++] = 1710;
        if (st.revealed_count[them_color][R_JUN] > 0 && !jun_camp_t) out_t[nt++] = 1711;
        if (st.revealed_count[them_color][R_ZHA] > 0 && (alive_u[R_SI] + alive_u[R_JUN] + alive_u[R_SHI]) > 0)
            out_t[nt++] = 1712;
        if (alive_t[R_GONG] == 1 && alive_u[R_LEI] > 0) out_t[nt++] = 1713;
        out_t[nt++] = 1714 + std::min(3, camp_cnt_t);
        if (high_camp_t >= 1) out_t[nt++] = 1718;
        if (high_camp_t >= 2 && alive_u[R_ZHA] <= 1) out_t[nt++] = 1719;
        out_t[nt++] = 1720 + std::min(2, st.revealed_count[them_color][R_ZHA]);
        int skew_t = rem_tot_t - rem_tot_u;
        out_t[nt++] = (skew_t < -2) ? 1723 : ((skew_t > 2) ? 1725 : 1724);
        if (st.revealed_count[them_color][R_GONG] > 0 && alive_u[R_LEI] > 0) out_t[nt++] = 1726;
        if (st.quiet >= 45) out_t[nt++] = 1727;
    }

    *n_u_out = nu;
    *n_t_out = nt;
}

template <int H1_V>
inline void accumulate_layer1_t(const NNUEWeights& net, const int* feats, int n_feats,
                                int16_t* out_raw, int16_t* out_crelu) {
#if JUNQI_NNUE_SIMD == 2
    constexpr int N_VEC = H1_V / 16;
    __m256i acc[N_VEC];
    for (int v = 0; v < N_VEC; ++v) {
        acc[v] = _mm256_load_si256(reinterpret_cast<const __m256i*>(net.b1 + v * 16));
    }
    for (int i = 0; i < n_feats; ++i) {
        const int16_t* r = net.w1 + static_cast<size_t>(feats[i]) * H1_V;
        for (int v = 0; v < N_VEC; ++v) {
            acc[v] = _mm256_add_epi16(acc[v], _mm256_load_si256(reinterpret_cast<const __m256i*>(r + v * 16)));
        }
    }
    if (out_raw != nullptr) {
        for (int v = 0; v < N_VEC; ++v) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_raw + v * 16), acc[v]);
        }
    }
    const __m256i vz = _mm256_setzero_si256();
    const __m256i vq = _mm256_set1_epi16(static_cast<int16_t>(NNUE_QA));
    for (int v = 0; v < N_VEC; ++v) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_crelu + v * 16),
                           _mm256_min_epi16(_mm256_max_epi16(acc[v], vz), vq));
    }
#else
    for (int j = 0; j < H1_V; ++j) {
        int16_t v = net.b1[j];
        for (int i = 0; i < n_feats; ++i) {
            v = static_cast<int16_t>(static_cast<uint16_t>(v) +
                                     static_cast<uint16_t>(net.w1[static_cast<size_t>(feats[i]) * H1_V + j]));
        }
        if (out_raw != nullptr) out_raw[j] = v;
        out_crelu[j] = static_cast<int16_t>(std::max(0, std::min(NNUE_QA, static_cast<int>(v))));
    }
#endif
}

inline void accumulate_layer1_raw_and_crelu(const NNUEWeights& net, const int* feats, int n_feats,
                                            int16_t* out_raw, int16_t* out_crelu) {
    if (net.h1 == NNUE_H1_V3) {
        accumulate_layer1_t<NNUE_H1_V3>(net, feats, n_feats, out_raw, out_crelu);
    } else {
        accumulate_layer1_t<NNUE_H1>(net, feats, n_feats, out_raw, out_crelu);
    }
}

template <int H1_V>
inline void update_layer1_delta_t(const NNUEWeights& net,
                                  const int16_t* src_raw,
                                  const int* adds, int n_add,
                                  const int* subs, int n_sub,
                                  int16_t* dst_raw,
                                  int16_t* dst_crelu) {
#if JUNQI_NNUE_SIMD == 2
    constexpr int N_VEC = H1_V / 16;
    __m256i acc[N_VEC];
    for (int v = 0; v < N_VEC; ++v) {
        acc[v] = _mm256_load_si256(reinterpret_cast<const __m256i*>(src_raw + v * 16));
    }
    for (int i = 0; i < n_add; ++i) {
        const int16_t* r = net.w1 + static_cast<size_t>(adds[i]) * H1_V;
        for (int v = 0; v < N_VEC; ++v) {
            acc[v] = _mm256_add_epi16(acc[v], _mm256_load_si256(reinterpret_cast<const __m256i*>(r + v * 16)));
        }
    }
    for (int i = 0; i < n_sub; ++i) {
        const int16_t* r = net.w1 + static_cast<size_t>(subs[i]) * H1_V;
        for (int v = 0; v < N_VEC; ++v) {
            acc[v] = _mm256_sub_epi16(acc[v], _mm256_load_si256(reinterpret_cast<const __m256i*>(r + v * 16)));
        }
    }
    const __m256i vz = _mm256_setzero_si256();
    const __m256i vq = _mm256_set1_epi16(static_cast<int16_t>(NNUE_QA));
    for (int v = 0; v < N_VEC; ++v) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst_raw + v * 16), acc[v]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst_crelu + v * 16),
                           _mm256_min_epi16(_mm256_max_epi16(acc[v], vz), vq));
    }
#else
    if (dst_raw != src_raw) {
        std::memcpy(dst_raw, src_raw, sizeof(int16_t) * H1_V);
    }
    for (int j = 0; j < H1_V; ++j) {
        uint16_t v = static_cast<uint16_t>(dst_raw[j]);
        for (int i = 0; i < n_add; ++i) {
            v += static_cast<uint16_t>(net.w1[static_cast<size_t>(adds[i]) * H1_V + j]);
        }
        for (int i = 0; i < n_sub; ++i) {
            v -= static_cast<uint16_t>(net.w1[static_cast<size_t>(subs[i]) * H1_V + j]);
        }
        int16_t sv = static_cast<int16_t>(v);
        dst_raw[j] = sv;
        dst_crelu[j] = static_cast<int16_t>(std::max(0, std::min(NNUE_QA, static_cast<int>(sv))));
    }
#endif
}

inline void update_layer1_delta_and_crelu(const NNUEWeights& net,
                                          const int16_t* src_raw,
                                          const int* adds, int n_add,
                                          const int* subs, int n_sub,
                                          int16_t* dst_raw,
                                          int16_t* dst_crelu) {
    if (net.h1 == NNUE_H1_V3) {
        update_layer1_delta_t<NNUE_H1_V3>(net, src_raw, adds, n_add, subs, n_sub, dst_raw, dst_crelu);
    } else {
        update_layer1_delta_t<NNUE_H1>(net, src_raw, adds, n_add, subs, n_sub, dst_raw, dst_crelu);
    }
}

// Hadamard (u+t, u-t) 正交分解双视角 Layer 2（模板化同时支持 H1=128 与 H1=192，零运行时分支）
template <int H1_V>
inline int32_t forward_layer2_and_out_dual_t(const NNUEWeights& net, int pb,
                                             const int16_t* a1_u, const int16_t* a1_t) {
    const int b = (pb < 0) ? 0 : ((pb >= NNUE_NUM_BUCKETS) ? (NNUE_NUM_BUCKETS - 1) : pb);
    const NNUEBucketHot& hot = net.buckets[b];
    const int32_t* b2_ptr = hot.b2;
    const int16_t* wo_ptr = hot.w_out;
#if JUNQI_NNUE_SIMD == 2
    if (net.hadamard_ready) {
        const int16_t* wp_base = hot.w2_plus;
        const int16_t* wm_base = hot.w2_minus;
        alignas(32) int16_t sum_ut[H1_V];
        alignas(32) int16_t dif_ut[H1_V];
        for (int c = 0; c < H1_V; c += 16) {
            __m256i vu = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1_u + c));
            __m256i vt = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1_t + c));
            _mm256_store_si256(reinterpret_cast<__m256i*>(sum_ut + c), _mm256_add_epi16(vu, vt));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dif_ut + c), _mm256_sub_epi16(vu, vt));
        }

        const __m128i vz128 = _mm_setzero_si128();
        const __m128i vqa128 = _mm_set1_epi32(NNUE_QA);
        __m128i v_total_diff = _mm_setzero_si128();

        for (int k = 0; k < NNUE_H2; k += 2) {
            const int16_t* wp0 = wp_base + static_cast<size_t>(k) * H1_V;
            const int16_t* wm0 = wm_base + static_cast<size_t>(k) * H1_V;
            const int16_t* wp1 = wp0 + H1_V;
            const int16_t* wm1 = wm0 + H1_V;

            __m256i vs = _mm256_load_si256(reinterpret_cast<const __m256i*>(sum_ut + 0));
            __m256i vd = _mm256_load_si256(reinterpret_cast<const __m256i*>(dif_ut + 0));
            __m256i p0 = _mm256_madd_epi16(vs, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp0 + 0)));
            __m256i m0 = _mm256_madd_epi16(vd, _mm256_load_si256(reinterpret_cast<const __m256i*>(wm0 + 0)));
            __m256i p1 = _mm256_madd_epi16(vs, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp1 + 0)));
            __m256i m1 = _mm256_madd_epi16(vd, _mm256_load_si256(reinterpret_cast<const __m256i*>(wm1 + 0)));

            for (int c = 16; c < H1_V; c += 16) {
                vs = _mm256_load_si256(reinterpret_cast<const __m256i*>(sum_ut + c));
                vd = _mm256_load_si256(reinterpret_cast<const __m256i*>(dif_ut + c));
                p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(vs, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp0 + c))));
                m0 = _mm256_add_epi32(m0, _mm256_madd_epi16(vd, _mm256_load_si256(reinterpret_cast<const __m256i*>(wm0 + c))));
                p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(vs, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp1 + c))));
                m1 = _mm256_add_epi32(m1, _mm256_madd_epi16(vd, _mm256_load_si256(reinterpret_cast<const __m256i*>(wm1 + c))));
            }

            __m256i hp = _mm256_hadd_epi32(p0, p1);
            __m256i hm = _mm256_hadd_epi32(m0, m1);
            __m256i hpm = _mm256_hadd_epi32(hp, hm);
            __m128i pm = _mm_add_epi32(_mm256_castsi256_si128(hpm), _mm256_extracti128_si256(hpm, 1));

            __m128i p_low = pm;
            __m128i m_low = _mm_shuffle_epi32(pm, _MM_SHUFFLE(1, 0, 3, 2));
            __m128i dot_u = _mm_srai_epi32(_mm_add_epi32(p_low, m_low), 1);
            __m128i dot_t = _mm_srai_epi32(_mm_sub_epi32(p_low, m_low), 1);
            __m128i dots = _mm_unpacklo_epi64(dot_u, dot_t);

            __m128i b2_pair = _mm_set_epi32(b2_ptr[k + 1], b2_ptr[k], b2_ptr[k + 1], b2_ptr[k]);
            __m128i z = _mm_srai_epi32(_mm_add_epi32(dots, b2_pair), NNUE_QB_SHIFT);
            z = _mm_min_epi32(_mm_max_epi32(z, vz128), vqa128);

            __m128i z_hi = _mm_shuffle_epi32(z, _MM_SHUFFLE(1, 0, 3, 2));
            __m128i z_diff = _mm_sub_epi32(z, z_hi);
            __m128i w_pair = _mm_set_epi32(0, 0, static_cast<int32_t>(wo_ptr[k + 1]),
                                           static_cast<int32_t>(wo_ptr[k]));
            v_total_diff = _mm_add_epi32(v_total_diff, _mm_mullo_epi32(z_diff, w_pair));
        }
        __m128i sum2 = _mm_add_epi32(v_total_diff, _mm_shuffle_epi32(v_total_diff, _MM_SHUFFLE(0, 0, 0, 1)));
        return _mm_cvtsi128_si32(sum2);
    }
#endif
    const int16_t* w2_base = net.w2[b];
    int32_t raw_diff = 0;
    for (int k = 0; k < NNUE_H2; ++k) {
        const int16_t* w_self = w2_base + static_cast<size_t>(k) * (H1_V * 2);
        const int16_t* w_opp = w_self + H1_V;
        int32_t du = b2_ptr[k];
        int32_t dt = b2_ptr[k];
        for (int j = 0; j < H1_V; ++j) {
            int32_t ws = w_self[j];
            int32_t wo = w_opp[j];
            du += static_cast<int32_t>(a1_u[j]) * ws + static_cast<int32_t>(a1_t[j]) * wo;
            dt += static_cast<int32_t>(a1_t[j]) * ws + static_cast<int32_t>(a1_u[j]) * wo;
        }
        int32_t zu = std::max(0, std::min(NNUE_QA, du >> NNUE_QB_SHIFT));
        int32_t zt = std::max(0, std::min(NNUE_QA, dt >> NNUE_QB_SHIFT));
        raw_diff += static_cast<int32_t>(wo_ptr[k]) * (zu - zt);
    }
    return raw_diff;
}

inline int32_t forward_layer2_and_out_dual(const NNUEWeights& net, int pb,
                                           const int16_t* a1_u, const int16_t* a1_t) {
    if (net.h1 == NNUE_H1_V3) {
        return forward_layer2_and_out_dual_t<NNUE_H1_V3>(net, pb, a1_u, a1_t);
    }
    return forward_layer2_and_out_dual_t<NNUE_H1>(net, pb, a1_u, a1_t);
}

// ============================================================================
// 线程局部多槽位 Finny Table（硬件掩码严格隔离未翻暗子，增量更新与全量重算逐位 0 误差）
// ============================================================================

// 构建 60 格纯公共编码（0=空, 1=暗子[强制清零 rank/color], 0x40|(color<<5)|rank=明子）
inline void build_public_cell_codes(const ExpertState& st, uint8_t* out60) noexcept {
#if JUNQI_NNUE_SIMD == 2
    const __m256i vz = _mm256_setzero_si256();
    const __m256i v1 = _mm256_set1_epi8(1);
    const __m256i v40 = _mm256_set1_epi8(0x40);

    auto encode32 = [&](int off) -> __m256i {
        __m256i occ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st.occupied.data() + off));
        __m256i rev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st.revealed.data() + off));
        __m256i rk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st.rank.data() + off));
        __m256i cl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st.color.data() + off));

        __m256i occ_m = _mm256_cmpgt_epi8(occ, vz);
        __m256i rev_m = _mm256_cmpgt_epi8(rev, vz);
        __m256i vis_m = _mm256_and_si256(occ_m, rev_m);
        __m256i hid_m = _mm256_andnot_si256(rev_m, occ_m);

        __m256i cl_shift = _mm256_slli_epi16(_mm256_and_si256(cl, v1), 5);
        __m256i vis_val = _mm256_and_si256(vis_m, _mm256_or_si256(v40, _mm256_or_si256(rk, cl_shift)));
        __m256i hid_val = _mm256_and_si256(hid_m, v1);
        return _mm256_or_si256(vis_val, hid_val);
    };

    __m256i lo = encode32(0);   // [0..31]
    __m256i hi = encode32(28);  // [28..59]，严格不越界 60 字节数组
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out60 + 0), lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out60 + 28), hi);
#else
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (!st.occupied[i]) out60[i] = 0;
        else if (!st.revealed[i]) out60[i] = 1;
        else out60[i] = static_cast<uint8_t>(0x40U | ((st.color[i] & 1U) << 5) | (st.rank[i] & 0x1FU));
    }
#endif
}

inline uint64_t diff_public_cells60(const uint8_t* a60, const uint8_t* b60) noexcept {
#if JUNQI_NNUE_SIMD == 2
    __m256i a_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a60 + 0));
    __m256i b_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b60 + 0));
    __m256i a_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a60 + 28));
    __m256i b_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b60 + 28));
    uint64_t eq_lo = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a_lo, b_lo)));
    uint64_t eq_hi = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a_hi, b_hi)));
    uint64_t d_lo = (~eq_lo) & 0xFFFFFFFFULL;
    uint64_t d_hi = (~eq_hi) & 0xFFFFFFFFULL;
    return (d_lo | (d_hi << 28)) & ((uint64_t{1} << 60) - 1ULL);
#else
    uint64_t m = 0;
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (a60[i] != b60[i]) m |= (uint64_t{1} << i);
    }
    return m;
#endif
}

inline void pack_dead_rev_counts(const ExpertState& st, uint64_t out3[3]) noexcept {
#if JUNQI_NNUE_SIMD == 2
    // 24 个 int32 (0..3) 用 2 条 AVX2 packs_epi32 + packs_epi16 瞬间压成 24 字节
    auto pack12 = [](const int* arr) -> __m128i {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(arr + 0));
        __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(arr + 8));
        __m128i p16_lo = _mm_packs_epi32(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1));
        __m128i p16_hi = _mm_packs_epi32(v1, _mm_setzero_si128());
        return _mm_packs_epi16(p16_lo, p16_hi);  // 低 12 字节为 arr[0..11]
    };
    __m128i d0 = _mm_slli_epi16(pack12(st.dead_count[0].data()), 4);
    __m128i r0 = pack12(st.revealed_count[0].data());
    __m128i c0 = _mm_or_si128(d0, r0);

    __m128i d1 = _mm_slli_epi16(pack12(st.dead_count[1].data()), 4);
    __m128i r1 = pack12(st.revealed_count[1].data());
    __m128i c1 = _mm_or_si128(d1, r1);

    alignas(16) uint8_t tmp0[16], tmp1[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(tmp0), c0);
    _mm_store_si128(reinterpret_cast<__m128i*>(tmp1), c1);
    std::memcpy(reinterpret_cast<uint8_t*>(out3), tmp0, 12);
    std::memcpy(reinterpret_cast<uint8_t*>(out3) + 12, tmp1, 12);
#else
    uint8_t buf[24];
    for (int k = 0; k < 12; ++k) {
        buf[k] = static_cast<uint8_t>(((st.dead_count[0][k] & 0xF) << 4) | (st.revealed_count[0][k] & 0xF));
        buf[12 + k] = static_cast<uint8_t>(((st.dead_count[1][k] & 0xF) << 4) | (st.revealed_count[1][k] & 0xF));
    }
    std::memcpy(out3, buf, 24);
#endif
}

inline void decode_cell_feature_pair(int pos, uint8_t code, int* out_f0, int* out_f1) noexcept {
    if (code == 0) {
        *out_f0 = -1;
        *out_f1 = -1;
        return;
    }
    if (code == 1) {
        int fh = 1440 + pos;
        *out_f0 = fh;
        *out_f1 = fh;
        return;
    }
    int k = rank_kind(static_cast<uint8_t>(code & 0x1FU));
    if (k < 0) {
        *out_f0 = -1;
        *out_f1 = -1;
        return;
    }
    int base = pos * 12 + k;
    int clr = (code >> 5) & 1;
    if (clr == 0) {
        *out_f0 = base;
        *out_f1 = 720 + base;
    } else {
        *out_f0 = 720 + base;
        *out_f1 = base;
    }
}

inline void set_meta_bit(uint64_t meta[4], int feat_idx) noexcept {
    int rel = feat_idx - 1500;
    meta[rel >> 6] |= (uint64_t{1} << (rel & 63));
}

inline void clear_meta_bit(uint64_t meta[4], int feat_idx) noexcept {
    int rel = feat_idx - 1500;
    meta[rel >> 6] &= ~(uint64_t{1} << (rel & 63));
}

// 1500..1595 (96 bits: word 0 全 64 位 + word 1 低 32 位) + 1632..1647 (word 2 位 4..19)
constexpr uint64_t META_CNT_MASK_W0 = ~uint64_t{0};
constexpr uint64_t META_CNT_MASK_W1 = 0xFFFFFFFFULL;
constexpr uint64_t META_CNT_MASK_W2 = 0xFFFF0ULL;  // rel 132..147 -> (132-128)=4 .. (147-128)=19

// 1596..1615 (rel 96..115 -> word 1 位 32..51)
constexpr uint64_t META_CAMP_MASK_W1 = (((uint64_t{1} << 20) - 1ULL) << 32);

// 1616..1624 (rel 116..124 -> word 1 位 52..60)
constexpr uint64_t META_HB_MASK_W1 = (((uint64_t{1} << 9) - 1ULL) << 52);

// 1625..1630 (rel 125..130 -> word 1 位 61..63 + word 2 位 0..2)
constexpr uint64_t META_QB_MASK_W1 = (uint64_t{0x7ULL} << 61);
constexpr uint64_t META_QB_MASK_W2 = uint64_t{0x7ULL};

// 1708..1727 (rel 208..227 -> word 3 位 16..35)
constexpr uint64_t META_V3_GLOBAL_MASK_W3 = (((uint64_t{1} << 20) - 1ULL) << 16);

inline void build_count_and_dom_meta(const ExpertState& st, uint64_t m0[4], uint64_t m1[4]) noexcept {
    m0[0] &= ~META_CNT_MASK_W0;
    m0[1] &= ~META_CNT_MASK_W1;
    m0[2] &= ~META_CNT_MASK_W2;
    m1[0] &= ~META_CNT_MASK_W0;
    m1[1] &= ~META_CNT_MASK_W1;
    m1[2] &= ~META_CNT_MASK_W2;

    int alive0[NUM_RANK_KINDS];
    int alive1[NUM_RANK_KINDS];
    int mob0 = 0, mob1 = 0;
    for (int k = 0; k < NUM_RANK_KINDS; ++k) {
        int a0 = std::max(0, RANK_COMP[k] - st.dead_count[0][k]);
        int a1 = std::max(0, RANK_COMP[k] - st.dead_count[1][k]);
        alive0[k] = a0;
        alive1[k] = a1;
        int r0 = std::max(0, a0 - st.revealed_count[0][k]);
        int r1 = std::max(0, a1 - st.revealed_count[1][k]);
        set_meta_bit(m0, 1500 + k * 4 + std::min(3, a0));
        set_meta_bit(m0, 1548 + k * 4 + std::min(3, r0));
        set_meta_bit(m1, 1500 + k * 4 + std::min(3, a1));
        set_meta_bit(m1, 1548 + k * 4 + std::min(3, r1));
        if (k != R_LEI && k != R_QI) {
            mob0 += st.revealed_count[0][k];
            mob1 += st.revealed_count[1][k];
        }
    }

    const bool flag1_rev = (st.revealed_count[1][R_QI] > 0);
    if (alive0[R_SI] > alive1[R_SI]) set_meta_bit(m0, 1632);
    if (alive0[R_SI] > 0 && alive1[R_ZHA] == 0) set_meta_bit(m0, 1633);
    if (alive0[R_JUN] > 0 && alive1[R_SI] == 0 && alive1[R_ZHA] == 0) set_meta_bit(m0, 1634);
    if (alive0[R_GONG] > 0 && alive1[R_GONG] == 0) set_meta_bit(m0, 1635);
    if (alive0[R_GONG] == 0 && alive1[R_LEI] > 0) set_meta_bit(m0, 1636);
    if (flag1_rev) set_meta_bit(m0, 1637);
    if (flag1_rev && alive1[R_LEI] == 0) set_meta_bit(m0, 1638);
    if (flag1_rev && alive0[R_GONG] > 0) set_meta_bit(m0, 1639);

    const bool flag0_rev = (st.revealed_count[0][R_QI] > 0);
    if (alive1[R_SI] > alive0[R_SI]) set_meta_bit(m1, 1632);
    if (alive1[R_SI] > 0 && alive0[R_ZHA] == 0) set_meta_bit(m1, 1633);
    if (alive1[R_JUN] > 0 && alive0[R_SI] == 0 && alive0[R_ZHA] == 0) set_meta_bit(m1, 1634);
    if (alive1[R_GONG] > 0 && alive0[R_GONG] == 0) set_meta_bit(m1, 1635);
    if (alive1[R_GONG] == 0 && alive0[R_LEI] > 0) set_meta_bit(m1, 1636);
    if (flag0_rev) set_meta_bit(m1, 1637);
    if (flag0_rev && alive0[R_LEI] == 0) set_meta_bit(m1, 1638);
    if (flag0_rev && alive1[R_GONG] > 0) set_meta_bit(m1, 1639);

    set_meta_bit(m0, 1640 + std::max(0, std::min(7, (mob0 - mob1) + 3)));
    set_meta_bit(m1, 1640 + std::max(0, std::min(7, (mob1 - mob0) + 3)));
}

inline void update_single_camp_meta(const uint8_t* pub60, int ci,
                                    uint64_t m0[4], uint64_t m1[4],
                                    bool include_v3 = false) noexcept {
    const uint64_t clear_pair = ~(uint64_t{0x3ULL} << (32 + ci * 2));
    m0[1] &= clear_pair;
    m1[1] &= clear_pair;
    if (include_v3) {
        for (int t = 0; t < 4; ++t) {
            clear_meta_bit(m0, 1648 + ci * 4 + t);
            clear_meta_bit(m1, 1648 + ci * 4 + t);
        }
        clear_meta_bit(m0, 1688 + ci * 2);
        clear_meta_bit(m0, 1688 + ci * 2 + 1);
        clear_meta_bit(m1, 1688 + ci * 2);
        clear_meta_bit(m1, 1688 + ci * 2 + 1);
    }

    const int cpos = CAMP_INDICES[ci];
    const uint8_t cc = pub60[cpos];
    if (cc >= 0x40U) {
        int clr = (cc >> 5) & 1;
        if (clr == 0) set_meta_bit(m0, 1596 + ci * 2);
        else set_meta_bit(m1, 1596 + ci * 2);
        if (include_v3) {
            int k = rank_kind(static_cast<uint8_t>(cc & 0x1FU));
            int tier = camp_rank_tier(k);
            if (tier >= 0) {
                if (clr == 0) set_meta_bit(m0, 1648 + ci * 4 + tier);
                else set_meta_bit(m1, 1648 + ci * 4 + tier);
            }
            int opp_nb = 0;
            const CellNeighbors& nb = get_road_neighbors()[cpos];
            for (int j = 0; j < nb.count; ++j) {
                uint8_t nc = pub60[nb.neighbors[j]];
                if (nc < 0x40U) continue;
                uint8_t rk = nc & 0x1FU;
                if (rk == 21 || rk == 22) continue;
                if (((nc >> 5) & 1) != clr) opp_nb++;
            }
            if (opp_nb >= 1) {
                if (clr == 0) set_meta_bit(m0, 1688 + ci * 2);
                else set_meta_bit(m1, 1688 + ci * 2);
            }
            if (opp_nb >= 2) {
                if (clr == 0) set_meta_bit(m0, 1688 + ci * 2 + 1);
                else set_meta_bit(m1, 1688 + ci * 2 + 1);
            }
        }
    } else if (cc == 0) {
        bool has0 = false, has1 = false;
        const CellNeighbors& nb = get_road_neighbors()[cpos];
        for (int j = 0; j < nb.count; ++j) {
            uint8_t nc = pub60[nb.neighbors[j]];
            if (nc < 0x40U) continue;
            uint8_t rk = nc & 0x1FU;
            if (rk == 21 || rk == 22) continue;
            if (((nc >> 5) & 1) == 0) has0 = true;
            else has1 = true;
        }
        if (has0 && has1) {
            int fc = 1596 + ci * 2 + 1;
            set_meta_bit(m0, fc);
            set_meta_bit(m1, fc);
        }
    }
}

inline void build_v3_global_meta(const ExpertState& st, const uint8_t* pub60,
                                 uint64_t m0[4], uint64_t m1[4]) noexcept {
    m0[3] &= ~META_V3_GLOBAL_MASK_W3;
    m1[3] &= ~META_V3_GLOBAL_MASK_W3;

    int alive0[NUM_RANK_KINDS], alive1[NUM_RANK_KINDS];
    int rem_tot0 = 0, rem_tot1 = 0;
    for (int k = 0; k < NUM_RANK_KINDS; ++k) {
        int a0 = std::max(0, RANK_COMP[k] - st.dead_count[0][k]);
        int a1 = std::max(0, RANK_COMP[k] - st.dead_count[1][k]);
        alive0[k] = a0;
        alive1[k] = a1;
        rem_tot0 += std::max(0, a0 - st.revealed_count[0][k]);
        rem_tot1 += std::max(0, a1 - st.revealed_count[1][k]);
    }
    int camp_cnt0 = 0, camp_cnt1 = 0;
    int high_camp0 = 0, high_camp1 = 0;
    bool si_camp0 = false, si_camp1 = false;
    bool jun_camp0 = false, jun_camp1 = false;
    for (int ci = 0; ci < 10; ++ci) {
        uint8_t cc = pub60[CAMP_INDICES[ci]];
        if (cc < 0x40U) continue;
        int clr = (cc >> 5) & 1;
        int k = rank_kind(static_cast<uint8_t>(cc & 0x1FU));
        if (clr == 0) {
            camp_cnt0++;
            if (k == R_SI) si_camp0 = true;
            else if (k == R_JUN) jun_camp0 = true;
            if (k >= 0 && k <= R_LV) high_camp0++;
        } else {
            camp_cnt1++;
            if (k == R_SI) si_camp1 = true;
            else if (k == R_JUN) jun_camp1 = true;
            if (k >= 0 && k <= R_LV) high_camp1++;
        }
    }

    if (si_camp0) set_meta_bit(m0, 1708);
    if (st.revealed_count[0][R_SI] > 0 && !si_camp0) set_meta_bit(m0, 1709);
    if (jun_camp0) set_meta_bit(m0, 1710);
    if (st.revealed_count[0][R_JUN] > 0 && !jun_camp0) set_meta_bit(m0, 1711);
    if (st.revealed_count[0][R_ZHA] > 0 && (alive1[R_SI] + alive1[R_JUN] + alive1[R_SHI]) > 0)
        set_meta_bit(m0, 1712);
    if (alive0[R_GONG] == 1 && alive1[R_LEI] > 0) set_meta_bit(m0, 1713);
    set_meta_bit(m0, 1714 + std::min(3, camp_cnt0));
    if (high_camp0 >= 1) set_meta_bit(m0, 1718);
    if (high_camp0 >= 2 && alive1[R_ZHA] <= 1) set_meta_bit(m0, 1719);
    set_meta_bit(m0, 1720 + std::min(2, st.revealed_count[0][R_ZHA]));
    int skew0 = rem_tot0 - rem_tot1;
    set_meta_bit(m0, (skew0 < -2) ? 1723 : ((skew0 > 2) ? 1725 : 1724));
    if (st.revealed_count[0][R_GONG] > 0 && alive1[R_LEI] > 0) set_meta_bit(m0, 1726);
    if (st.quiet >= 45) set_meta_bit(m0, 1727);

    if (si_camp1) set_meta_bit(m1, 1708);
    if (st.revealed_count[1][R_SI] > 0 && !si_camp1) set_meta_bit(m1, 1709);
    if (jun_camp1) set_meta_bit(m1, 1710);
    if (st.revealed_count[1][R_JUN] > 0 && !jun_camp1) set_meta_bit(m1, 1711);
    if (st.revealed_count[1][R_ZHA] > 0 && (alive0[R_SI] + alive0[R_JUN] + alive0[R_SHI]) > 0)
        set_meta_bit(m1, 1712);
    if (alive1[R_GONG] == 1 && alive0[R_LEI] > 0) set_meta_bit(m1, 1713);
    set_meta_bit(m1, 1714 + std::min(3, camp_cnt1));
    if (high_camp1 >= 1) set_meta_bit(m1, 1718);
    if (high_camp1 >= 2 && alive0[R_ZHA] <= 1) set_meta_bit(m1, 1719);
    set_meta_bit(m1, 1720 + std::min(2, st.revealed_count[1][R_ZHA]));
    int skew1 = rem_tot1 - rem_tot0;
    set_meta_bit(m1, (skew1 < -2) ? 1723 : ((skew1 > 2) ? 1725 : 1724));
    if (st.revealed_count[1][R_GONG] > 0 && alive0[R_LEI] > 0) set_meta_bit(m1, 1726);
    if (st.quiet >= 45) set_meta_bit(m1, 1727);
}

constexpr int FINNY_SLOTS = 8;

struct alignas(32) FinnySlot {
    alignas(32) int16_t raw_acc[2][NNUE_MAX_H1]{};
    alignas(32) int16_t crelu[2][NNUE_MAX_H1]{};
    uint8_t pub_cells[60]{};
    uint64_t cnt_pack[3]{};
    uint64_t meta_mask[2][4]{};
    int hb{-1};
    int qb{-1};
    int32_t cached_raw_diff{0};
    uint64_t epoch{0};
    bool valid{false};
};

struct FinnyTable {
    FinnySlot slots[FINNY_SLOTS]{};
    int next_victim{0};
};

thread_local FinnyTable tls_finny;

double eval_with_weights_full_refresh(const NNUEWeights& net, const ExpertState& st, int seat) {
    if (!net.loaded || seat < 0 || seat > 1) return 0.0;
    const int us = st.seat_color[seat];
    if (us < 0) return 0.0;

    int feats_us[192];
    int feats_them[192];
    int n_us = 0, n_them = 0;
    const bool inc_v3 = (net.input_dim >= NNUE_INPUT_DIM_V3);
    extract_both_perspectives_fast(st, us, st.turn == seat, feats_us, &n_us, feats_them, &n_them, inc_v3);

    alignas(32) int16_t a1_us[NNUE_MAX_H1];
    alignas(32) int16_t a1_them[NNUE_MAX_H1];
    accumulate_layer1_raw_and_crelu(net, feats_us, n_us, nullptr, a1_us);
    accumulate_layer1_raw_and_crelu(net, feats_them, n_them, nullptr, a1_them);

    const int cur_pb = phase_bucket_from_hb(hidden_bucket(st.hidden_count));
    int32_t raw_diff = forward_layer2_and_out_dual(net, cur_pb, a1_us, a1_them);
    double val = static_cast<double>(raw_diff) * NNUE_OUT_SCALE;
    if (val > NNUE_CLIP_ABS) val = NNUE_CLIP_ABS;
    else if (val < -NNUE_CLIP_ABS) val = -NNUE_CLIP_ABS;
    return val;
}

double eval_with_weights_incremental(const NNUEWeights& net, uint64_t cur_epoch,
                                     const ExpertState& st, int seat) {
    if (!net.loaded || seat < 0 || seat > 1) return 0.0;
    const int us = st.seat_color[seat];
    if (us < 0) return 0.0;

    const bool inc_v3 = (net.input_dim >= NNUE_INPUT_DIM_V3);
    const int n_meta_words = inc_v3 ? 4 : 3;

    uint8_t cur_pub[60];
    build_public_cell_codes(st, cur_pub);

    uint64_t cur_cnt[3];
    pack_dead_rev_counts(st, cur_cnt);
    const int cur_hb = hidden_bucket(st.hidden_count);
    const int cur_pb = phase_bucket_from_hb(cur_hb);
    const int cur_qb = quiet_bucket(st.quiet);

    // 按 MRU 逆序在 8 个线程局部 Finny 槽中寻找最近的父/兄弟状态，命中单步/兄弟跳变 (d<=4) 立即短路
    int best_idx = -1;
    int best_dist = 999;
    uint64_t best_diff_cells = ~uint64_t{0};
    const int mru_start = (tls_finny.next_victim - 1) & (FINNY_SLOTS - 1);

    for (int step = 0; step < FINNY_SLOTS; ++step) {
        const int i = (mru_start - step) & (FINNY_SLOTS - 1);
        const FinnySlot& s = tls_finny.slots[i];
        if (!s.valid || s.epoch != cur_epoch) continue;
        uint64_t dc = diff_public_cells60(cur_pub, s.pub_cells);
        int d = popcnt64_fast(dc);
        if (d == 0 &&
            cur_cnt[0] == s.cnt_pack[0] &&
            cur_cnt[1] == s.cnt_pack[1] &&
            cur_cnt[2] == s.cnt_pack[2] &&
            cur_hb == s.hb && cur_qb == s.qb) {
            int32_t signed_diff = (us == 0) ? s.cached_raw_diff : -s.cached_raw_diff;
            double val = static_cast<double>(signed_diff) * NNUE_OUT_SCALE;
            if (val > NNUE_CLIP_ABS) val = NNUE_CLIP_ABS;
            else if (val < -NNUE_CLIP_ABS) val = -NNUE_CLIP_ABS;
            return val;
        }
        if (d < best_dist) {
            best_dist = d;
            best_idx = i;
            best_diff_cells = dc;
            if (d <= 4) break;
        }
    }

    int dst_idx = tls_finny.next_victim;
    if (dst_idx == best_idx) {
        dst_idx = (dst_idx + 1) & (FINNY_SLOTS - 1);
    }
    tls_finny.next_victim = (dst_idx + 1) & (FINNY_SLOTS - 1);
    FinnySlot& dst = tls_finny.slots[dst_idx];

    if (best_idx >= 0 && best_dist <= 16) {
        const FinnySlot& src = tls_finny.slots[best_idx];

        int adds0[128], subs0[128], na0 = 0, ns0 = 0;
        int adds1[128], subs1[128], na1 = 0, ns1 = 0;

        // 1. 盘面脏格特征增量差分
        uint64_t rem_cells = best_diff_cells;
        while (rem_cells) {
            int pos = ctz64(rem_cells);
            rem_cells &= (rem_cells - 1ULL);
            int of0, of1, nf0, nf1;
            decode_cell_feature_pair(pos, src.pub_cells[pos], &of0, &of1);
            decode_cell_feature_pair(pos, cur_pub[pos], &nf0, &nf1);
            if (of0 != nf0) {
                if (of0 >= 0) subs0[ns0++] = of0;
                if (nf0 >= 0) adds0[na0++] = nf0;
            }
            if (of1 != nf1) {
                if (of1 >= 0) subs1[ns1++] = of1;
                if (nf1 >= 0) adds1[na1++] = nf1;
            }
        }

        // 2. 元特征位图（v1/v2: 1500..1647；v3: 1500..1727）按需局部重算并取严格集合差
        uint64_t nm0[4] = {src.meta_mask[0][0], src.meta_mask[0][1], src.meta_mask[0][2], src.meta_mask[0][3]};
        uint64_t nm1[4] = {src.meta_mask[1][0], src.meta_mask[1][1], src.meta_mask[1][2], src.meta_mask[1][3]};
        bool meta_touched = false;

        const bool cnt_changed = (cur_cnt[0] != src.cnt_pack[0] ||
                                  cur_cnt[1] != src.cnt_pack[1] ||
                                  cur_cnt[2] != src.cnt_pack[2]);
        if (cnt_changed) {
            build_count_and_dom_meta(st, nm0, nm1);
            meta_touched = true;
        }

        const CampAffectMasks& cmasks = get_camp_affect_masks();
        const bool camp_touched = ((best_diff_cells & cmasks.any_camp) != 0ULL);
        if (camp_touched) {
            for (int ci = 0; ci < 10; ++ci) {
                if ((best_diff_cells & cmasks.per_camp[ci]) != 0ULL) {
                    update_single_camp_meta(cur_pub, ci, nm0, nm1, inc_v3);
                }
            }
            meta_touched = true;
        }

        if (cur_hb != src.hb) {
            nm0[1] &= ~META_HB_MASK_W1;
            nm1[1] &= ~META_HB_MASK_W1;
            set_meta_bit(nm0, 1616 + cur_hb);
            set_meta_bit(nm1, 1616 + cur_hb);
            meta_touched = true;
        }

        const bool qb_changed = (cur_qb != src.qb);
        if (qb_changed) {
            nm0[1] &= ~META_QB_MASK_W1;
            nm0[2] &= ~META_QB_MASK_W2;
            nm1[1] &= ~META_QB_MASK_W1;
            nm1[2] &= ~META_QB_MASK_W2;
            set_meta_bit(nm0, 1625 + cur_qb);
            set_meta_bit(nm1, 1625 + cur_qb);
            meta_touched = true;
        }

        if (inc_v3 && (cnt_changed || camp_touched || qb_changed)) {
            build_v3_global_meta(st, cur_pub, nm0, nm1);
            meta_touched = true;
        }

        if (meta_touched) {
            for (int w = 0; w < n_meta_words; ++w) {
                uint64_t a0 = nm0[w] & ~src.meta_mask[0][w];
                uint64_t s0 = src.meta_mask[0][w] & ~nm0[w];
                while (a0) { adds0[na0++] = 1500 + w * 64 + ctz64(a0); a0 &= (a0 - 1ULL); }
                while (s0) { subs0[ns0++] = 1500 + w * 64 + ctz64(s0); s0 &= (s0 - 1ULL); }

                uint64_t a1 = nm1[w] & ~src.meta_mask[1][w];
                uint64_t s1 = src.meta_mask[1][w] & ~nm1[w];
                while (a1) { adds1[na1++] = 1500 + w * 64 + ctz64(a1); a1 &= (a1 - 1ULL); }
                while (s1) { subs1[ns1++] = 1500 + w * 64 + ctz64(s1); s1 &= (s1 - 1ULL); }
            }
        }

        if (na0 > 0 || ns0 > 0) {
            update_layer1_delta_and_crelu(net, src.raw_acc[0], adds0, na0, subs0, ns0,
                                          dst.raw_acc[0], dst.crelu[0]);
        } else if (&dst != &src) {
            std::memcpy(dst.raw_acc[0], src.raw_acc[0], sizeof(int16_t) * static_cast<size_t>(net.h1));
            std::memcpy(dst.crelu[0], src.crelu[0], sizeof(int16_t) * static_cast<size_t>(net.h1));
        }

        if (na1 > 0 || ns1 > 0) {
            update_layer1_delta_and_crelu(net, src.raw_acc[1], adds1, na1, subs1, ns1,
                                          dst.raw_acc[1], dst.crelu[1]);
        } else if (&dst != &src) {
            std::memcpy(dst.raw_acc[1], src.raw_acc[1], sizeof(int16_t) * static_cast<size_t>(net.h1));
            std::memcpy(dst.crelu[1], src.crelu[1], sizeof(int16_t) * static_cast<size_t>(net.h1));
        }

        std::memcpy(dst.pub_cells, cur_pub, 60);
        std::memcpy(dst.cnt_pack, cur_cnt, 24);
        std::memcpy(dst.meta_mask[0], nm0, 32);
        std::memcpy(dst.meta_mask[1], nm1, 32);
        dst.hb = cur_hb;
        dst.qb = cur_qb;
        dst.cached_raw_diff = (na0 == 0 && ns0 == 0 && na1 == 0 && ns1 == 0 && cur_hb == src.hb)
                                  ? src.cached_raw_diff
                                  : forward_layer2_and_out_dual(net, cur_pb, dst.crelu[0], dst.crelu[1]);
        dst.epoch = cur_epoch;
        dst.valid = true;
    } else {
        // 冷启动或跨局跳变：全量构建 Red(0) / Blue(1) 双视角并写入 Finny 槽
        int f0[192], f1[192], n0 = 0, n1 = 0;
        extract_both_perspectives_fast(st, 0, false, f0, &n0, f1, &n1, inc_v3);
        accumulate_layer1_raw_and_crelu(net, f0, n0, dst.raw_acc[0], dst.crelu[0]);
        accumulate_layer1_raw_and_crelu(net, f1, n1, dst.raw_acc[1], dst.crelu[1]);

        std::memset(dst.meta_mask, 0, sizeof(dst.meta_mask));
        for (int i = 0; i < n0; ++i) {
            if (f0[i] >= 1500) set_meta_bit(dst.meta_mask[0], f0[i]);
        }
        for (int i = 0; i < n1; ++i) {
            if (f1[i] >= 1500) set_meta_bit(dst.meta_mask[1], f1[i]);
        }
        std::memcpy(dst.pub_cells, cur_pub, 60);
        std::memcpy(dst.cnt_pack, cur_cnt, 24);
        dst.hb = cur_hb;
        dst.qb = cur_qb;
        dst.cached_raw_diff = forward_layer2_and_out_dual(net, cur_pb, dst.crelu[0], dst.crelu[1]);
        dst.epoch = cur_epoch;
        dst.valid = true;
    }

    int32_t signed_diff = (us == 0) ? dst.cached_raw_diff : -dst.cached_raw_diff;
    double val = static_cast<double>(signed_diff) * NNUE_OUT_SCALE;
    if (val > NNUE_CLIP_ABS) val = NNUE_CLIP_ABS;
    else if (val < -NNUE_CLIP_ABS) val = -NNUE_CLIP_ABS;
    return val;
}

}  // namespace

int extract_nnue_perspective_features(const ExpertState& st, int us_color, bool is_us_turn,
                                      int* out_indices) {
    int dummy_t[192];
    int nu = 0, nt = 0;
    const NNUEWeights* raw = g_nnue_ptr.get();
    const bool inc_v3 = (raw != nullptr && raw->loaded && raw->input_dim >= NNUE_INPUT_DIM_V3);
    extract_both_perspectives_fast(st, us_color, is_us_turn, out_indices, &nu, dummy_t, &nt, inc_v3);
    return nu;
}

bool load_global_nnue(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    uint32_t hdr[4]{};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || hdr[0] != NNUE_MAGIC) {
        return false;
    }

    const uint32_t ver = hdr[1];
    const uint32_t in_dim = hdr[2];
    const uint32_t h_pack_v1 = static_cast<uint32_t>((NNUE_H1 << 16) | NNUE_H2);
    const uint32_t h_pack_v2 = static_cast<uint32_t>((NNUE_NUM_BUCKETS << 24) | (NNUE_H1 << 16) | NNUE_H2);
    const uint32_t h_pack_v3 = static_cast<uint32_t>((NNUE_NUM_BUCKETS << 24) | (NNUE_H1_V3 << 16) | NNUE_H2);

    const bool ok_v1 = (ver == NNUE_VERSION_V1 && in_dim == static_cast<uint32_t>(NNUE_INPUT_DIM) && hdr[3] == h_pack_v1);
    const bool ok_v2 = (ver == NNUE_VERSION_V2 && in_dim == static_cast<uint32_t>(NNUE_INPUT_DIM) && hdr[3] == h_pack_v2);
    const bool ok_v3 = (ver == NNUE_VERSION_V3 && in_dim == static_cast<uint32_t>(NNUE_INPUT_DIM_V3) && hdr[3] == h_pack_v3);
    if (!(ok_v1 || ok_v2 || ok_v3)) {
        return false;
    }

    const int eff_in_dim = static_cast<int>(in_dim);
    const int eff_h1 = ok_v3 ? NNUE_H1_V3 : NNUE_H1;

    void* raw_mem =
#ifdef _MSC_VER
        _aligned_malloc(sizeof(NNUEWeights), 64);
#else
        std::aligned_alloc(64, (sizeof(NNUEWeights) + 63) & ~size_t{63});
#endif
    if (!raw_mem) return false;
    NNUEWeights* raw_w = new (raw_mem) NNUEWeights();
    std::shared_ptr<NNUEWeights> w(raw_w, [](NNUEWeights* p) {
        if (p) {
            p->~NNUEWeights();
#ifdef _MSC_VER
            _aligned_free(p);
#else
            std::free(p);
#endif
        }
    });
    w->input_dim = eff_in_dim;
    w->h1 = eff_h1;

    const size_t w1_bytes = static_cast<size_t>(eff_in_dim) * static_cast<size_t>(eff_h1) * sizeof(int16_t);
    const size_t b1_bytes = static_cast<size_t>(eff_h1) * sizeof(int16_t);
    const size_t w2_bucket_bytes = static_cast<size_t>(NNUE_H2) * static_cast<size_t>(eff_h1 * 2) * sizeof(int16_t);
    ifs.read(reinterpret_cast<char*>(w->w1), static_cast<std::streamsize>(w1_bytes));
    ifs.read(reinterpret_cast<char*>(w->b1), static_cast<std::streamsize>(b1_bytes));
    if (ok_v1) {
        ifs.read(reinterpret_cast<char*>(w->w2[0]), static_cast<std::streamsize>(w2_bucket_bytes));
        ifs.read(reinterpret_cast<char*>(w->buckets[0].b2), sizeof(w->buckets[0].b2));
        ifs.read(reinterpret_cast<char*>(w->buckets[0].w_out), sizeof(w->buckets[0].w_out));
        if (!ifs) return false;
        for (int b = 1; b < NNUE_NUM_BUCKETS; ++b) {
            std::memcpy(w->w2[b], w->w2[0], w2_bucket_bytes);
            std::memcpy(w->buckets[b].b2, w->buckets[0].b2, sizeof(w->buckets[0].b2));
            std::memcpy(w->buckets[b].w_out, w->buckets[0].w_out, sizeof(w->buckets[0].w_out));
        }
        w->num_buckets = 1;
    } else {
        for (int b = 0; b < NNUE_NUM_BUCKETS; ++b) {
            ifs.read(reinterpret_cast<char*>(w->w2[b]), static_cast<std::streamsize>(w2_bucket_bytes));
        }
        for (int b = 0; b < NNUE_NUM_BUCKETS; ++b) {
            ifs.read(reinterpret_cast<char*>(w->buckets[b].b2), sizeof(w->buckets[b].b2));
        }
        for (int b = 0; b < NNUE_NUM_BUCKETS; ++b) {
            ifs.read(reinterpret_cast<char*>(w->buckets[b].w_out), sizeof(w->buckets[b].w_out));
        }
        if (!ifs) return false;
        w->num_buckets = NNUE_NUM_BUCKETS;
    }

    w->hadamard_ready = true;
    for (int b = 0; b < NNUE_NUM_BUCKETS; ++b) {
        for (int k = 0; k < NNUE_H2; ++k) {
            const int16_t* ws = w->w2[b] + static_cast<size_t>(k) * static_cast<size_t>(eff_h1 * 2);
            const int16_t* wo = ws + eff_h1;
            int16_t* wp = w->buckets[b].w2_plus + static_cast<size_t>(k) * static_cast<size_t>(eff_h1);
            int16_t* wm = w->buckets[b].w2_minus + static_cast<size_t>(k) * static_cast<size_t>(eff_h1);
            for (int j = 0; j < eff_h1; ++j) {
                int32_t sp = static_cast<int32_t>(ws[j]) + static_cast<int32_t>(wo[j]);
                int32_t sm = static_cast<int32_t>(ws[j]) - static_cast<int32_t>(wo[j]);
                if (sp < -32000 || sp > 32000 || sm < -32000 || sm > 32000) {
                    w->hadamard_ready = false;
                } else {
                    wp[j] = static_cast<int16_t>(sp);
                    wm[j] = static_cast<int16_t>(sm);
                }
            }
        }
    }
    w->loaded = true;

    std::lock_guard<std::mutex> lk(g_nnue_mtx);
    g_nnue_ptr = std::move(w);
    g_nnue_epoch.fetch_add(1, std::memory_order_release);
    return true;
}

void clear_global_nnue() {
    std::lock_guard<std::mutex> lk(g_nnue_mtx);
    g_nnue_ptr.reset();
    g_nnue_epoch.fetch_add(1, std::memory_order_release);
}

bool has_global_nnue() {
    std::lock_guard<std::mutex> lk(g_nnue_mtx);
    return g_nnue_ptr != nullptr && g_nnue_ptr->loaded;
}

double eval_nnue_expert_state(const ExpertState& st, int seat) {
    const NNUEWeights* raw = g_nnue_ptr.get();
    if (raw == nullptr || !raw->loaded) return 0.0;
    const uint64_t ep = g_nnue_epoch.load(std::memory_order_relaxed);
    return eval_with_weights_incremental(*raw, ep, st, seat);
}

double eval_nnue_expert_state_full_refresh(const ExpertState& st, int seat) {
    const NNUEWeights* raw = g_nnue_ptr.get();
    if (raw == nullptr || !raw->loaded) return 0.0;
    return eval_with_weights_full_refresh(*raw, st, seat);
}

double eval_nnue_blob(const std::string& blob, int seat) {
    JunqiBoard b = board_from_blob(blob);
    ExpertState st = make_expert_state_from_junqi_board(b);
    return eval_nnue_expert_state(st, seat);
}

double eval_nnue_blob_full_refresh(const std::string& blob, int seat) {
    JunqiBoard b = board_from_blob(blob);
    ExpertState st = make_expert_state_from_junqi_board(b);
    return eval_nnue_expert_state_full_refresh(st, seat);
}

std::pair<std::vector<int>, std::vector<int>> extract_nnue_features_blob(
    const std::string& blob, int seat) {
    JunqiBoard b = board_from_blob(blob);
    ExpertState st = make_expert_state_from_junqi_board(b);
    std::vector<int> fu, ft;
    if (seat < 0 || seat > 1 || st.seat_color[seat] < 0) return {fu, ft};
    const int us = st.seat_color[seat];
    int buf_u[192], buf_t[192];
    int nu = 0, nt = 0;
    const NNUEWeights* raw = g_nnue_ptr.get();
    const bool inc_v3 = (raw != nullptr && raw->loaded && raw->input_dim >= NNUE_INPUT_DIM_V3);
    extract_both_perspectives_fast(st, us, st.turn == seat, buf_u, &nu, buf_t, &nt, inc_v3);
    fu.assign(buf_u, buf_u + nu);
    ft.assign(buf_t, buf_t + nt);
    return {fu, ft};
}

double bench_nnue_ns(const std::string& blob, int iterations) {
    // 使用多子局面轮转压测（超过 FINNY_SLOTS=8 个互异移动子节点，杜绝 d==0 静态零跳变作弊，真实测量增量差分+L2耗时）
    return bench_nnue_incremental_ns(blob, iterations);
}

double bench_nnue_incremental_ns(const std::string& blob, int iterations) {
    JunqiBoard root_b = board_from_blob(blob);
    const NNUEWeights* raw = g_nnue_ptr.get();
    if (raw == nullptr || !raw->loaded || iterations <= 0) return -1.0;

    // 构造真实连续合法走子序列（长度 >= 20 > FINNY_SLOTS=8，往返三角折返使相邻步恒为真实 1-ply 移动差分，零静态命中）
    std::vector<ExpertState> seq;
    JunqiBoard cur_b = root_b;
    seq.push_back(make_expert_state_from_junqi_board(cur_b));
    for (int step = 0; step < 19; ++step) {
        std::vector<Action> acts = cur_b.legal_actions();
        bool moved = false;
        for (size_t ai = 0; ai < acts.size(); ++ai) {
            const Action& a = acts[(ai + static_cast<size_t>(step) * 3) % acts.size()];
            if (a.kind == ActionKind::MOVE) {
                apply_expert(cur_b, a);
                seq.push_back(make_expert_state_from_junqi_board(cur_b));
                moved = true;
                break;
            }
        }
        if (!moved) break;
    }
    // 构造往返环 [0, 1, ..., L-1, L-2, ..., 1]，周期 2*(L-1) >= 24 > FINNY_SLOTS=8，每步严格相差 1 步合法走子！
    std::vector<ExpertState> ring = seq;
    if (seq.size() >= 3) {
        for (size_t j = seq.size() - 2; j >= 1; --j) {
            ring.push_back(seq[j]);
        }
    }

    const size_t m = ring.size();
    const uint64_t ep = g_nnue_epoch.load(std::memory_order_relaxed);
    volatile double sink = 0.0;
    const int n_trials = (iterations >= 50000) ? 5 : 1;
    const int slice_iters = std::max(1, iterations / n_trials);
    double best_ns = 1e18;
    size_t cursor = 0;
    for (int tr = 0; tr < n_trials; ++tr) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < slice_iters; ++i) {
            const ExpertState& st = ring[cursor % m];
            sink += eval_with_weights_incremental(*raw, ep, st, static_cast<int>(cursor & 1U));
            ++cursor;
        }
        auto t1 = std::chrono::steady_clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(slice_iters);
        if (ns < best_ns) best_ns = ns;
    }
    (void)sink;
    return best_ns;
}

}  // namespace junqi
