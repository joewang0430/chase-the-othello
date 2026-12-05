// Exact endgame solver: negamax with alpha-beta and principal variation search.
//
// solve_endgame(my, opp, &best) returns the final disc difference for the side to
// move under perfect play by both sides, and writes the best move (0-63, or -1 for
// a pass) through `best`. Build: cc -O3 -shared -fPIC -o libendgame.so endgame.c

#include <stdint.h>
#include <stdbool.h>
#include <limits.h>
#include <stdlib.h>

typedef uint64_t u64;

typedef struct { u64 board[2]; } Board;  // board[0] = side to move, board[1] = opponent

typedef struct {
    int pos;
    int score;
} ScoredMove;

#define MY_PIECES(b)    ((b).board[0])
#define OPP_PIECES(b)   ((b).board[1])
#define COUNT_BITS(x)   __builtin_popcountll(x)
#define MY_COUNT(b)     COUNT_BITS(MY_PIECES(b))
#define OPP_COUNT(b)    COUNT_BITS(OPP_PIECES(b))
#define SWAP_BOARD(b) do { u64 t=(b).board[0]; (b).board[0]=(b).board[1]; (b).board[1]=t; } while(0)

u64 generate_moves(Board board);
Board make_move(Board board, int pos);
int solve_endgame(uint64_t my_pieces, uint64_t opp_pieces, int* best_move);

static int get_sorted_moves(Board board, u64 moves, ScoredMove *sorted_moves);

static inline int final_score(Board b){
    return (int)MY_COUNT(b) - (int)OPP_COUNT(b);
}

static int perfect_search_pvs(Board board, int empties, int alpha, int beta, bool is_pv){
    u64 moves = generate_moves(board);
    if (!moves){
        Board opp = board; SWAP_BOARD(opp);
        u64 opp_moves = generate_moves(opp);
        if (!opp_moves){  // neither side can move: game over
            return final_score(board);
        }
        // Pass: the board is unchanged, so `empties` stays the same.
        int val = -perfect_search_pvs(opp, empties, -beta, -alpha, is_pv);
        return val;
    }
    if (empties == 0){
        return final_score(board);
    }

    int best = INT_MIN;
    ScoredMove sorted_moves[32];
    int move_count = get_sorted_moves(board, moves, sorted_moves);

    bool first_move = true;
    for (int i = 0; i < move_count; i++) {
        int pos = sorted_moves[i].pos;
        Board nb = make_move(board, pos);
        SWAP_BOARD(nb);

        int val;
        if (first_move) {
            // First move: full window.
            val = -perfect_search_pvs(nb, empties - 1, -beta, -alpha, true);
            first_move = false;
        } else {
            // Later moves: null window first, full window only if it fails high.
            val = -perfect_search_pvs(nb, empties - 1, -alpha - 1, -alpha, false);
            if (val > alpha && val < beta && is_pv) {
                val = -perfect_search_pvs(nb, empties - 1, -beta, -alpha, true);
            }
        }
        if (val > best) best = val;
        if (val > alpha) alpha = val;
        if (alpha >= beta) break;
    }
    return best;
}

int solve_endgame(uint64_t my_pieces, uint64_t opp_pieces, int* best_move){
    Board board = {{my_pieces, opp_pieces}};
    int empties = 64 - COUNT_BITS(my_pieces | opp_pieces);

    u64 moves = generate_moves(board);
    if (!moves){
        Board opp = board; SWAP_BOARD(opp);
        u64 opp_moves = generate_moves(opp);
        if (!opp_moves){ *best_move = -1; return final_score(board); }
        int score = -perfect_search_pvs(opp, empties, -INT_MAX, INT_MAX, true);
        *best_move = -1; return score;
    }

    int alpha = -INT_MAX, beta = INT_MAX;
    int best_score = INT_MIN; int best_pos = -1;
    ScoredMove sorted_moves[32];
    int move_count = get_sorted_moves(board, moves, sorted_moves);

    for (int i = 0; i < move_count; i++) {
        int pos = sorted_moves[i].pos;
        Board nb = make_move(board, pos);
        SWAP_BOARD(nb);
        int score = -perfect_search_pvs(nb, empties - 1, -beta, -alpha, true);
        if (score > best_score){ best_score = score; best_pos = pos; }
        if (score > alpha) alpha = score;
        if (alpha >= beta) break;
    }
    *best_move = best_pos;
    return best_score;
}

// Kogge-Stone style flood fill in each of the eight directions.
u64 generate_moves(Board board) {
    u64 my = MY_PIECES(board);
    u64 opp = OPP_PIECES(board);
    u64 opp_inner = opp & 0x7E7E7E7E7E7E7E7EULL;  // no wrap across the a/h files
    u64 moves = 0;
    u64 b_flip, b_opp_adj;

    b_flip = (my >> 1) & opp_inner;
    b_flip |= (b_flip >> 1) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner >> 1);
    b_flip |= (b_flip >> 2) & b_opp_adj;
    b_flip |= (b_flip >> 2) & b_opp_adj;
    moves |= (b_flip >> 1) & ~(my | opp);

    b_flip = (my << 1) & opp_inner;
    b_flip |= (b_flip << 1) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner << 1);
    b_flip |= (b_flip << 2) & b_opp_adj;
    b_flip |= (b_flip << 2) & b_opp_adj;
    moves |= (b_flip << 1) & ~(my | opp);

    b_flip = (my >> 8) & opp;
    b_flip |= (b_flip >> 8) & opp;
    b_opp_adj = opp & (opp >> 8);
    b_flip |= (b_flip >> 16) & b_opp_adj;
    b_flip |= (b_flip >> 16) & b_opp_adj;
    moves |= (b_flip >> 8) & ~(my | opp);

    b_flip = (my << 8) & opp;
    b_flip |= (b_flip << 8) & opp;
    b_opp_adj = opp & (opp << 8);
    b_flip |= (b_flip << 16) & b_opp_adj;
    b_flip |= (b_flip << 16) & b_opp_adj;
    moves |= (b_flip << 8) & ~(my | opp);

    b_flip = (my >> 7) & opp_inner;
    b_flip |= (b_flip >> 7) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner >> 7);
    b_flip |= (b_flip >> 14) & b_opp_adj;
    b_flip |= (b_flip >> 14) & b_opp_adj;
    moves |= (b_flip >> 7) & ~(my | opp);

    b_flip = (my << 7) & opp_inner;
    b_flip |= (b_flip << 7) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner << 7);
    b_flip |= (b_flip << 14) & b_opp_adj;
    b_flip |= (b_flip << 14) & b_opp_adj;
    moves |= (b_flip << 7) & ~(my | opp);

    b_flip = (my >> 9) & opp_inner;
    b_flip |= (b_flip >> 9) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner >> 9);
    b_flip |= (b_flip >> 18) & b_opp_adj;
    b_flip |= (b_flip >> 18) & b_opp_adj;
    moves |= (b_flip >> 9) & ~(my | opp);

    b_flip = (my << 9) & opp_inner;
    b_flip |= (b_flip << 9) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner << 9);
    b_flip |= (b_flip << 18) & b_opp_adj;
    b_flip |= (b_flip << 18) & b_opp_adj;
    moves |= (b_flip << 9) & ~(my | opp);

    return moves;
}

Board make_move(Board board, int pos) {
    u64 my = MY_PIECES(board);
    u64 opp = OPP_PIECES(board);
    u64 opp_inner = opp & 0x7E7E7E7E7E7E7E7EULL;
    u64 pos_bit = 1ULL << pos;
    u64 flipped = 0;
    u64 b_flip, b_opp_adj;

    b_flip = (pos_bit >> 1) & opp_inner;
    b_flip |= (b_flip >> 1) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner >> 1);
    b_flip |= (b_flip >> 2) & b_opp_adj;
    b_flip |= (b_flip >> 2) & b_opp_adj;
    if ((b_flip >> 1) & my) flipped |= b_flip;

    b_flip = (pos_bit << 1) & opp_inner;
    b_flip |= (b_flip << 1) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner << 1);
    b_flip |= (b_flip << 2) & b_opp_adj;
    b_flip |= (b_flip << 2) & b_opp_adj;
    if ((b_flip << 1) & my) flipped |= b_flip;

    b_flip = (pos_bit >> 8) & opp;
    b_flip |= (b_flip >> 8) & opp;
    b_opp_adj = opp & (opp >> 8);
    b_flip |= (b_flip >> 16) & b_opp_adj;
    b_flip |= (b_flip >> 16) & b_opp_adj;
    if ((b_flip >> 8) & my) flipped |= b_flip;

    b_flip = (pos_bit << 8) & opp;
    b_flip |= (b_flip << 8) & opp;
    b_opp_adj = opp & (opp << 8);
    b_flip |= (b_flip << 16) & b_opp_adj;
    b_flip |= (b_flip << 16) & b_opp_adj;
    if ((b_flip << 8) & my) flipped |= b_flip;

    b_flip = (pos_bit >> 7) & opp_inner;
    b_flip |= (b_flip >> 7) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner >> 7);
    b_flip |= (b_flip >> 14) & b_opp_adj;
    b_flip |= (b_flip >> 14) & b_opp_adj;
    if ((b_flip >> 7) & my) flipped |= b_flip;

    b_flip = (pos_bit << 7) & opp_inner;
    b_flip |= (b_flip << 7) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner << 7);
    b_flip |= (b_flip << 14) & b_opp_adj;
    b_flip |= (b_flip << 14) & b_opp_adj;
    if ((b_flip << 7) & my) flipped |= b_flip;

    b_flip = (pos_bit >> 9) & opp_inner;
    b_flip |= (b_flip >> 9) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner >> 9);
    b_flip |= (b_flip >> 18) & b_opp_adj;
    b_flip |= (b_flip >> 18) & b_opp_adj;
    if ((b_flip >> 9) & my) flipped |= b_flip;

    b_flip = (pos_bit << 9) & opp_inner;
    b_flip |= (b_flip << 9) & opp_inner;
    b_opp_adj = opp_inner & (opp_inner << 9);
    b_flip |= (b_flip << 18) & b_opp_adj;
    b_flip |= (b_flip << 18) & b_opp_adj;
    if ((b_flip << 9) & my) flipped |= b_flip;

    Board result;
    result.board[0] = my | pos_bit | flipped;
    result.board[1] = opp & ~flipped;
    return result;
}

// Move ordering: corners, then edges, then by number of discs flipped.
static int evaluate_move(Board board, int pos) {
    if (pos == 0 || pos == 7 || pos == 56 || pos == 63) {
        return 1000;
    }
    if (pos < 8 || pos >= 56 || (pos % 8) == 0 || (pos % 8) == 7) {
        return 100;
    }
    u64 my = MY_PIECES(board);
    Board test_board = make_move(board, pos);
    int flips = COUNT_BITS(MY_PIECES(test_board)) - COUNT_BITS(my) - 1;
    return flips * 10;
}

static int compare_moves(const void *a, const void *b) {
    const ScoredMove *ma = (const ScoredMove*)a;
    const ScoredMove *mb = (const ScoredMove*)b;
    return mb->score - ma->score;  // descending
}

static int get_sorted_moves(Board board, u64 moves, ScoredMove *sorted_moves) {
    int count = 0;
    u64 temp_moves = moves;
    while (temp_moves) {
        int pos = __builtin_ctzll(temp_moves);
        temp_moves &= (temp_moves - 1);
        sorted_moves[count].pos = pos;
        sorted_moves[count].score = evaluate_move(board, pos);
        count++;
    }
    qsort(sorted_moves, count, sizeof(ScoredMove), compare_moves);
    return count;
}
