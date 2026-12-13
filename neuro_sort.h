/* neuro_sort.h - Auto-Generated & Formally Verified Sorting Library (Z3 Proven) */
#ifndef NEURO_SORT_H
#define NEURO_SORT_H

#include <stddef.h>
#define NEURO_CAS(a, b) do { int _t = (a); if (_t > (b)) { (a) = (b); (b) = _t; } } while (0)

static inline void neuro_sort_4(int *arr) { /* 5 gates, 3 parallel cycles */
    /* Cycle 1 */ NEURO_CAS(arr[0], arr[1]); NEURO_CAS(arr[2], arr[3]);
    /* Cycle 2 */ NEURO_CAS(arr[1], arr[3]); NEURO_CAS(arr[0], arr[2]);
    /* Cycle 3 */ NEURO_CAS(arr[1], arr[2]);
}

static inline void neuro_sort_5(int *arr) { /* 9 gates, 5 parallel cycles */
    /* Cycle 1 */ NEURO_CAS(arr[0], arr[1]); NEURO_CAS(arr[2], arr[3]);
    /* Cycle 2 */ NEURO_CAS(arr[1], arr[4]); NEURO_CAS(arr[0], arr[3]);
    /* Cycle 3 */ NEURO_CAS(arr[1], arr[2]); NEURO_CAS(arr[3], arr[4]);
    /* Cycle 4 */ NEURO_CAS(arr[2], arr[3]); NEURO_CAS(arr[0], arr[1]);
    /* Cycle 5 */ NEURO_CAS(arr[1], arr[2]);
}

static inline void neuro_sort_6(int *arr) { /* 12 gates, 5 parallel cycles */
    /* Cycle 1 */ NEURO_CAS(arr[0], arr[1]); NEURO_CAS(arr[2], arr[3]); NEURO_CAS(arr[4], arr[5]);
    /* Cycle 2 */ NEURO_CAS(arr[0], arr[4]); NEURO_CAS(arr[1], arr[5]);
    /* Cycle 3 */ NEURO_CAS(arr[2], arr[4]); NEURO_CAS(arr[1], arr[3]);
    /* Cycle 4 */ NEURO_CAS(arr[3], arr[5]); NEURO_CAS(arr[0], arr[2]); NEURO_CAS(arr[1], arr[4]);
    /* Cycle 5 */ NEURO_CAS(arr[3], arr[4]); NEURO_CAS(arr[1], arr[2]);
}

static inline void neuro_sort_7(int *arr) { /* 16 gates, 6 parallel cycles */
    /* Cycle 1 */ NEURO_CAS(arr[0], arr[1]); NEURO_CAS(arr[2], arr[3]); NEURO_CAS(arr[4], arr[5]);
    /* Cycle 2 */ NEURO_CAS(arr[2], arr[4]); NEURO_CAS(arr[1], arr[3]); NEURO_CAS(arr[5], arr[6]);
    /* Cycle 3 */ NEURO_CAS(arr[0], arr[2]); NEURO_CAS(arr[1], arr[5]); NEURO_CAS(arr[3], arr[6]);
    /* Cycle 4 */ NEURO_CAS(arr[2], arr[4]); NEURO_CAS(arr[3], arr[5]);
    /* Cycle 5 */ NEURO_CAS(arr[1], arr[2]); NEURO_CAS(arr[3], arr[4]);
    /* Cycle 6 */ NEURO_CAS(arr[2], arr[3]); NEURO_CAS(arr[0], arr[1]); NEURO_CAS(arr[4], arr[5]);
}

static inline void neuro_sort_8(int *arr) { /* 19 gates, 6 parallel cycles */
    /* Cycle 1 */ NEURO_CAS(arr[0], arr[1]); NEURO_CAS(arr[2], arr[3]); NEURO_CAS(arr[4], arr[5]); NEURO_CAS(arr[6], arr[7]);
    /* Cycle 2 */ NEURO_CAS(arr[0], arr[6]); NEURO_CAS(arr[1], arr[7]); NEURO_CAS(arr[2], arr[4]); NEURO_CAS(arr[3], arr[5]);
    /* Cycle 3 */ NEURO_CAS(arr[1], arr[4]); NEURO_CAS(arr[0], arr[2]); NEURO_CAS(arr[5], arr[7]); NEURO_CAS(arr[3], arr[6]);
    /* Cycle 4 */ NEURO_CAS(arr[4], arr[5]); NEURO_CAS(arr[1], arr[2]);
    /* Cycle 5 */ NEURO_CAS(arr[4], arr[6]); NEURO_CAS(arr[2], arr[3]);
    /* Cycle 6 */ NEURO_CAS(arr[5], arr[6]); NEURO_CAS(arr[1], arr[2]); NEURO_CAS(arr[3], arr[4]);
}

static inline int neuro_sort_fixed(int *arr, size_t n) {
    switch (n) {
        case 0: case 1: return 1;
        case 2: NEURO_CAS(arr[0], arr[1]); return 1;
        case 3: NEURO_CAS(arr[0], arr[1]); NEURO_CAS(arr[1], arr[2]); NEURO_CAS(arr[0], arr[1]); return 1;
        case 4: neuro_sort_4(arr); return 1;
        case 5: neuro_sort_5(arr); return 1;
        case 6: neuro_sort_6(arr); return 1;
        case 7: neuro_sort_7(arr); return 1;
        case 8: neuro_sort_8(arr); return 1;
        default: return 0;
    }
}

#endif /* NEURO_SORT_H */