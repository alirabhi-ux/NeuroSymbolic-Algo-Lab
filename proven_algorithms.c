/* تم توليد هذا الملف آلياً بواسطة مختبر NeuroSymbolic_Lab */
#define CAS(a, b) do { int t = (a); if (t > (b)) { (a) = (b); (b) = t; } } while (0)

static inline void sort_4_proven(int *arr) {
    CAS(arr[0], arr[1]);
    CAS(arr[2], arr[3]);
    CAS(arr[1], arr[3]);
    CAS(arr[0], arr[2]);
    CAS(arr[1], arr[2]);
}

static inline void sort_5_proven(int *arr) {
    CAS(arr[0], arr[1]);
    CAS(arr[2], arr[3]);
    CAS(arr[3], arr[4]);
    CAS(arr[1], arr[4]);
    CAS(arr[1], arr[3]);
    CAS(arr[0], arr[2]);
    CAS(arr[1], arr[2]);
    CAS(arr[2], arr[3]);
    CAS(arr[0], arr[1]);
}

static inline void sort_6_proven(int *arr) {
    CAS(arr[0], arr[1]);
    CAS(arr[2], arr[3]);
    CAS(arr[4], arr[5]);
    CAS(arr[0], arr[4]);
    CAS(arr[1], arr[5]);
    CAS(arr[1], arr[4]);
    CAS(arr[2], arr[4]);
    CAS(arr[3], arr[5]);
    CAS(arr[0], arr[2]);
    CAS(arr[1], arr[3]);
    CAS(arr[1], arr[2]);
    CAS(arr[3], arr[4]);
}

static inline void sort_7_proven(int *arr) {
    CAS(arr[0], arr[1]);
    CAS(arr[2], arr[3]);
    CAS(arr[4], arr[5]);
    CAS(arr[1], arr[6]);
    CAS(arr[0], arr[1]);
    CAS(arr[2], arr[4]);
    CAS(arr[1], arr[4]);
    CAS(arr[3], arr[6]);
    CAS(arr[5], arr[6]);
    CAS(arr[0], arr[2]);
    CAS(arr[3], arr[5]);
    CAS(arr[1], arr[3]);
    CAS(arr[4], arr[5]);
    CAS(arr[1], arr[2]);
    CAS(arr[2], arr[3]);
    CAS(arr[3], arr[4]);
}
