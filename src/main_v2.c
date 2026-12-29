#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#ifdef BUILD_V2_DISTILLED
#include "bitboard_v2_distilled.h"
#define V2_CLASSIFY(p) classify_mnist_bitboard_v2_distilled(p)
#define V2_NAME "Bitboard v2 Distilled (6x6 Centered + int8 Conjunction)"
#else
#include "bitboard_v2_linear.h"
#define V2_CLASSIFY(p) classify_mnist_bitboard_v2_linear(p)
#define V2_NAME "Bitboard v2 Linear (6x6 Centered, Zero NN, Zero Float)"
#endif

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

    int ok = 0;
    for (int i = 0; i < N; i++) {
        if (V2_CLASSIFY(imgs + (size_t)i * 784) == lbls[i]) ok++;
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
            a += V2_CLASSIFY(p);
        }
        sink += a;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double total = (double)N * reps;
    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

    printf("Model:         %s [%s]\n", V2_NAME, isa);
    printf("Test accuracy: %.2f%% (%d / %d)\n", 100.0 * ok / N, ok, N);
    printf("Throughput:    %.0f images/sec (%.1f ns/image, %.3f us/image) [sink=%d]\n",
           total / secs, secs * 1e9 / total, secs * 1e6 / total, sink);

    free(imgs); free(lbls);
    return 0;
}
