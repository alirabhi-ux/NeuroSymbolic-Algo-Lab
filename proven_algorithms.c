/* تم توليد هذا الملف آلياً بواسطة مختبر NeuroSymbolic-Algo-Lab v2.0 */
/* البوابات مجمعة حسب دورات التوازي (Parallel Stages) لتعظيم سرعة المعالج */
#define CAS(a, b) do { int t = (a); if (t > (b)) { (a) = (b); (b) = t; } } while (0)

static inline void sort_4_parallel_proven(int *arr) { /* Depth: 3 cycles */
    /* Stage 1 */ CAS(arr[0], arr[1]); CAS(arr[2], arr[3]);
    /* Stage 2 */ CAS(arr[1], arr[3]); CAS(arr[0], arr[2]);
    /* Stage 3 */ CAS(arr[1], arr[2]);
}

static inline void sort_5_parallel_proven(int *arr) { /* Depth: 5 cycles */
    /* Stage 1 */ CAS(arr[0], arr[1]); CAS(arr[2], arr[3]);
    /* Stage 2 */ CAS(arr[1], arr[4]); CAS(arr[0], arr[3]);
    /* Stage 3 */ CAS(arr[3], arr[4]); CAS(arr[0], arr[2]);
    /* Stage 4 */ CAS(arr[1], arr[2]);
    /* Stage 5 */ CAS(arr[2], arr[3]); CAS(arr[0], arr[1]);
}

static inline void sort_6_parallel_proven(int *arr) { /* Depth: 5 cycles */
    /* Stage 1 */ CAS(arr[0], arr[1]); CAS(arr[2], arr[3]); CAS(arr[4], arr[5]);
    /* Stage 2 */ CAS(arr[0], arr[2]); CAS(arr[1], arr[4]); CAS(arr[3], arr[5]);
    /* Stage 3 */ CAS(arr[2], arr[3]); CAS(arr[4], arr[5]); CAS(arr[0], arr[1]);
    /* Stage 4 */ CAS(arr[3], arr[4]); CAS(arr[1], arr[2]);
    /* Stage 5 */ CAS(arr[2], arr[3]);
}

static inline void sort_7_parallel_proven(int *arr) { /* Depth: 6 cycles */
    /* Stage 1 */ CAS(arr[0], arr[1]); CAS(arr[2], arr[3]); CAS(arr[4], arr[5]);
    /* Stage 2 */ CAS(arr[1], arr[3]); CAS(arr[2], arr[4]); CAS(arr[5], arr[6]);
    /* Stage 3 */ CAS(arr[0], arr[4]); CAS(arr[3], arr[6]); CAS(arr[1], arr[5]);
    /* Stage 4 */ CAS(arr[0], arr[2]); CAS(arr[3], arr[4]);
    /* Stage 5 */ CAS(arr[3], arr[5]); CAS(arr[1], arr[2]);
    /* Stage 6 */ CAS(arr[0], arr[1]); CAS(arr[2], arr[3]); CAS(arr[4], arr[5]);
}
