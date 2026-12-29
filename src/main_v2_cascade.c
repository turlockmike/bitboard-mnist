#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "bitboard_v2_cascade.h"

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
        fread(lbls, 1, N, fl) != (size_t)N) return 1;
    fclose(fi); fclose(fl);

    int ok = 0, s1 = 0, s1ok = 0, s2 = 0, s2ok = 0;
    for (int i = 0; i < N; i++) {
        int st = 0;
        int p = classify_mnist_v2_cascade(imgs + (size_t)i * 784, &st);
        if (st == 1) { s1++; if (p == lbls[i]) { ok++; s1ok++; } }
        else         { s2++; if (p == lbls[i]) { ok++; s2ok++; } }
    }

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
            a += classify_mnist_v2_cascade(p, NULL);
        }
        sink += a;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double total = (double)N * reps;
    double ns = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / total;
    printf("Model:         Bitboard v2 Fast Cascade [AVX2]\n");
    printf("Test accuracy: %.2f%% (%d / %d, %d errors)\n", 100.0 * ok / N, ok, N, N - ok);
    printf("Stage routing: S1-Fast=%.1f%% (%.2f%% acc) | S2-Distilled=%.1f%% (%.2f%% acc)\n",
           100.0 * s1 / N, s1 ? 100.0 * s1ok / s1 : 0.0,
           100.0 * s2 / N, s2 ? 100.0 * s2ok / s2 : 0.0);
    printf("Throughput:    %.0f images/sec (%.1f ns/image, %.3f us/image) [sink=%d]\n",
           1e9 / ns, ns, ns / 1000.0, sink);
    free(imgs); free(lbls);
    return 0;
}
