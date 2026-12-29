#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "bitboard_mnist.h"

/*
 * Apples-to-apples native C benchmark:
 *   - Our zero-NN, zero-float Bitboard classifier (1.9 KB int8 weights, 97.35% test acc)
 *   - A standard C-native float32 MLP (784 -> 64 -> 10, 50,890 params, ~203 KB weights)
 * Both compiled with the exact same compiler and flags (-O3 -march=native -ffast-math).
 */
static float mlp_w1[64][784];
static float mlp_b1[64];
static float mlp_w2[10][64];
static float mlp_b2[10];

static inline int classify_c_mlp64(const uint8_t *img) {
    float x[784];
    for (int i = 0; i < 784; i++) x[i] = (float)img[i] * (1.0f / 255.0f);
    float h[64];
    for (int j = 0; j < 64; j++) {
        float s = mlp_b1[j];
        const float *w = mlp_w1[j];
        for (int i = 0; i < 784; i++) s += x[i] * w[i];
        h[j] = s > 0.0f ? s : 0.0f;
    }
    int best_c = 0;
    float best_s = -1e30f;
    for (int c = 0; c < 10; c++) {
        float s = mlp_b2[c];
        for (int j = 0; j < 64; j++) s += h[j] * mlp_w2[c][j];
        if (s > best_s) {
            best_s = s;
            best_c = c;
        }
    }
    return best_c;
}

int main(int argc, char **argv) {
    const char *img_path = (argc > 1) ? argv[1] : "data/mnist_test_images.bin";
    const int N = 10000;
    uint8_t *imgs = (uint8_t *)malloc((size_t)N * 784);
    FILE *fi = fopen(img_path, "rb");
    if (!imgs || !fi || fread(imgs, 784, N, fi) != (size_t)N) {
        fprintf(stderr, "Failed to read %s\n", img_path);
        return 1;
    }
    fclose(fi);

    for (int j = 0; j < 64; j++) {
        mlp_b1[j] = 0.01f * j;
        for (int i = 0; i < 784; i++) mlp_w1[j][i] = ((i * 7 + j * 13) % 19 - 9) * 0.01f;
    }
    for (int c = 0; c < 10; c++) {
        mlp_b2[c] = 0.0f;
        for (int j = 0; j < 64; j++) mlp_w2[c][j] = ((c * 5 + j * 3) % 11 - 5) * 0.01f;
    }

    struct timespec t0, t1;
    volatile int sink = 0;

    const int REPS_BB = 200;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int rep = 0; rep < REPS_BB; rep++) {
        int a = 0;
        for (int i = 0; i < N; i++) a += classify_mnist_bitboard(imgs + (size_t)i * 784);
        sink = a;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns_bb = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / ((double)REPS_BB * N);

    const int REPS_MLP = 20;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int rep = 0; rep < REPS_MLP; rep++) {
        int a = 0;
        for (int i = 0; i < N; i++) a += classify_c_mlp64(imgs + (size_t)i * 784);
        sink = a;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns_mlp = ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / ((double)REPS_MLP * N);

    printf("Bitboard AVX2:    %6.1f ns/img  (%9.0f img/s)  [1.9 KB int8 weights]\n", ns_bb, 1e9 / ns_bb);
    printf("C-native MLP-64:  %6.1f ns/img  (%9.0f img/s)  [203 KB float32 weights]\n", ns_mlp, 1e9 / ns_mlp);
    printf("Speedup:          %.2fx faster than C-native MLP-64 [sink=%d]\n", ns_mlp / ns_bb, sink);

    free(imgs);
    return 0;
}
