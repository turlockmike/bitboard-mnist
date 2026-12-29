#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "auto_compiled.h"

int main(int argc, char **argv) {
    const char *img_path = (argc > 1) ? argv[1] : "data/mnist_test_images.bin";
    const char *lbl_path = (argc > 2) ? argv[2] : "data/mnist_test_labels.bin";
    const int reps = (argc > 3) ? atoi(argv[3]) : 200;
    const int N = 10000;
    uint8_t *im = (uint8_t *)malloc((size_t)N * 784);
    uint8_t *lb = (uint8_t *)malloc((size_t)N);
    FILE *f1 = fopen(img_path, "rb"), *f2 = fopen(lbl_path, "rb");
    if (!im || !lb || !f1 || !f2 || fread(im, 784, N, f1) != (size_t)N || fread(lb, 1, N, f2) != (size_t)N) return 1;
    fclose(f1); fclose(f2);
    int ok = 0, s1 = 0, s1ok = 0, s2 = 0, s2ok = 0;
    for (int i = 0; i < N; i++) {
        int st = 0;
        int p = classify_auto_cascade_avx2(im + (size_t)i * 784, &st);
        if (st == 1) { s1++; if (p == lb[i]) { ok++; s1ok++; } }
        else         { s2++; if (p == lb[i]) { ok++; s2ok++; } }
    }
    volatile int sink = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < reps; r++) {
        int a = 0;
        for (int i = 0; i < N; i++) {
            const uint8_t *p = im + (size_t)i * 784;
            __asm__ volatile("" : "+r"(p) :: "memory");
            a += classify_auto_cascade_avx2(p, NULL);
        }
        sink += a;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / ((double)reps * N);
    printf("Auto-Compiled AVX2 Cascade (trained on 50k, NO teacher) -> Official 10k Test:\n");
    printf("  Accuracy:   %.2f%% (%d / %d, %d errors)\n", 100.0 * ok / N, ok, N, N - ok);
    printf("  Routing:    S1=%.1f%% (%.2f%% acc) | S2=%.1f%% (%.2f%% acc)\n",
           100.0 * s1 / N, 100.0 * s1ok / s1, 100.0 * s2 / N, 100.0 * s2ok / s2);
    printf("  Throughput: %.0f images/sec (%.1f ns/image) [sink=%d]\n", 1e9 / ns, ns, sink);
    free(im); free(lb);
    return 0;
}
