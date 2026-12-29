#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "bitboard_v3_cascade.h"

int main(int argc, char **argv) {
    const char *img_path = (argc > 1) ? argv[1] : "data/mnist_test_images.bin";
    const char *lbl_path = (argc > 2) ? argv[2] : "data/mnist_test_labels.bin";
    const int reps = (argc > 3) ? atoi(argv[3]) : 200;
    const int N = 10000;

    uint8_t *imgs = (uint8_t *)malloc((size_t)N * 784);
    uint8_t *lbls = (uint8_t *)malloc((size_t)N);
    FILE *fi = fopen(img_path, "rb");
    FILE *fl = fopen(lbl_path, "rb");
    if (!imgs || !lbls || !fi || !fl ||
        fread(imgs, 784, N, fi) != (size_t)N ||
        fread(lbls, 1, N, fl) != (size_t)N) {
        fprintf(stderr, "Failed to read %s / %s\n", img_path, lbl_path);
        return 1;
    }
    fclose(fi); fclose(fl);

    int ok = 0, st_cnt[4] = {0}, st_ok[4] = {0};
    for (int i = 0; i < N; i++) {
        int st = 0;
        int pred = classify_mnist_v3_cascade(imgs + (size_t)i * 784, &st);
        st_cnt[st]++;
        if (pred == lbls[i]) { ok++; st_ok[st]++; }
    }

#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    const char *isa = "AVX2";
#else
    const char *isa = "Scalar C99";
#endif

    volatile int sink = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < reps; r++) {
        int a = 0;
        for (int i = 0; i < N; i++) {
            const uint8_t *p = imgs + (size_t)i * 784;
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(p) :: "memory");
#endif
            a += classify_mnist_v3_cascade(p, NULL);
        }
        sink += a;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double total = (double)N * reps;
    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

    printf("Model:         Bitboard v3 2-Stage Cascade [%s]\n", isa);
    printf("Test accuracy: %.2f%% (%d / %d, %d errors)\n", 100.0 * ok / N, ok, N, N - ok);
    printf("Stage routing: S1-Fast=%.1f%% (%.2f%% acc) | S2-Deep=%.1f%% (%.2f%% acc)\n",
           100.0 * st_cnt[1] / N, st_cnt[1] ? 100.0 * st_ok[1] / st_cnt[1] : 0.0,
           100.0 * st_cnt[2] / N, st_cnt[2] ? 100.0 * st_ok[2] / st_cnt[2] : 0.0);
    printf("Throughput:    %.0f images/sec (%.1f ns/image, %.3f us/image) [sink=%d]\n",
           total / secs, secs * 1e9 / total, secs * 1e6 / total, sink);

    free(imgs); free(lbls);
    return 0;
}
