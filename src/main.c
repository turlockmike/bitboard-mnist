#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "bitboard_mnist.h"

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
        fprintf(stderr, "Failed to read MNIST test binaries (%s, %s).\n"
                        "Run: python scripts/train_export.py --export-data-only\n",
                img_path, lbl_path);
        return 1;
    }
    fclose(fi);
    fclose(fl);

    int correct = 0;
    int per_digit_ok[10] = {0}, per_digit_tot[10] = {0};
    for (int i = 0; i < N; i++) {
        int pred = classify_mnist_bitboard(imgs + (size_t)i * 784);
        int y = lbls[i];
        per_digit_tot[y]++;
        if (pred == y) {
            correct++;
            per_digit_ok[y]++;
        }
    }

#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    const char *mode = "AVX2";
#else
    const char *mode = "Scalar C99";
#endif

    printf("Mode:          %s\n", mode);
    printf("Test accuracy: %.2f%% (%d / %d)\n", 100.0 * correct / N, correct, N);
    printf("Weights size:  %zu bytes (%zu int8 weights + %zu int32 biases)\n",
           sizeof(BITBOARD_WEIGHTS) + sizeof(BITBOARD_BIAS),
           sizeof(BITBOARD_WEIGHTS), sizeof(BITBOARD_BIAS));

    volatile int sink = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < reps; r++) {
        int acc = 0;
        for (int i = 0; i < N; i++) {
            acc += classify_mnist_bitboard(imgs + (size_t)i * 784);
        }
        sink = acc;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    double total_imgs = (double)N * reps;
    double ns_per_img = (secs * 1e9) / total_imgs;
    printf("Throughput:    %.0f images/sec (%.1f ns/image, %.3f us/image) over %.0f images [sink=%d]\n",
           total_imgs / secs, ns_per_img, ns_per_img / 1000.0, total_imgs, sink);

    printf("\nPer-digit accuracy:\n");
    for (int d = 0; d < 10; d++) {
        printf("  Digit %d: %5.2f%% (%4d / %4d)\n",
               d, 100.0 * per_digit_ok[d] / per_digit_tot[d], per_digit_ok[d], per_digit_tot[d]);
    }

    free(imgs);
    free(lbls);
    return 0;
}
