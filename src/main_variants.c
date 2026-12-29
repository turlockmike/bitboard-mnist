#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#ifdef BUILD_TINY
#include "bitboard_tiny.h"
#define CLASSIFY(p) classify_mnist_tiny(p)
#define VARIANT_NAME "Tiny C (640B .text)"
#else
#include "bitboard_nomul.h"
#define CLASSIFY(p) classify_mnist_nomul(p)
#ifdef BITBOARD_EARLY_EXIT
#define VARIANT_NAME "Zero-Multiply Shift-Add + Symbolic Early-Exit"
#else
#define VARIANT_NAME "Zero-Multiply Shift-Add"
#endif
#endif

int main(int argc, char **argv) {
    const char *img_path = (argc > 1) ? argv[1] : "data/mnist_test_images.bin";
    const char *lbl_path = (argc > 2) ? argv[2] : "data/mnist_test_labels.bin";
    const int reps = (argc > 3) ? atoi(argv[3]) : 100;
    const int N = 10000;

    uint8_t *imgs = (uint8_t *)malloc((size_t)N * 784);
    uint8_t *lbls = (uint8_t *)malloc((size_t)N);
    FILE *fi = fopen(img_path, "rb");
    FILE *fl = fopen(lbl_path, "rb");
    if (!imgs || !lbls || !fi || !fl ||
        fread(imgs, 784, N, fi) != (size_t)N ||
        fread(lbls, 1, N, fl) != (size_t)N) return 1;
    fclose(fi); fclose(fl);

    int ok = 0;
    for (int i = 0; i < N; i++) if (CLASSIFY(imgs + (size_t)i * 784) == lbls[i]) ok++;

    volatile int sink = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < reps; r++) {
        int a = 0;
        for (int i = 0; i < N; i++) a += CLASSIFY(imgs + (size_t)i * 784);
        sink = a;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double total = (double)N * reps;
    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("Variant:       %s\n", VARIANT_NAME);
    printf("Test accuracy: %.2f%% (%d / %d)\n", 100.0 * ok / N, ok, N);
    printf("Throughput:    %.0f images/sec (%.1f ns/image) [sink=%d]\n",
           total / secs, secs * 1e9 / total, sink);
    free(imgs); free(lbls);
    return 0;
}
