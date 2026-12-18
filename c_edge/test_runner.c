/* Standalone Pure-C99 Benchmark & Verification Runner for CausalCircleMatch-D16 (INT8 + LUT-8bit).
 * Reads binary float32 log-Mel features [N, 32, 101], runs pure C99 inference,
 * verifies causality (future leakage = 0) & 10-frame streaming equivalence,
 * measures exact CPU latency (P50 / P95 / mean), and writes binary float32 logits [N, 12].
 */

#include "circlematch_edge.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
static double now_ms(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) {
        QueryPerformanceFrequency(&freq);
        init = 1;
    }
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input_mel.bin> <output_logits.bin>\n", argv[0]);
        return 1;
    }

    FILE *fin = fopen(argv[1], "rb");
    if (!fin) {
        fprintf(stderr, "Cannot open input file: %s\n", argv[1]);
        return 1;
    }

    int32_t N = 0;
    if (fread(&N, sizeof(int32_t), 1, fin) != 1 || N <= 0) {
        fprintf(stderr, "Invalid header in %s\n", argv[1]);
        fclose(fin);
        return 1;
    }

    const size_t sample_floats = (size_t)CM_N_MELS_H * (size_t)CM_FRAMES_H;
    float *all_mels = (float *)malloc((size_t)N * sample_floats * sizeof(float));
    float *all_logits = (float *)malloc((size_t)N * (size_t)CM_NUM_CLASSES_H * sizeof(float));
    double *lat_full_ms = (double *)malloc((size_t)N * sizeof(double));
    if (!all_mels || !all_logits || !lat_full_ms) {
        fprintf(stderr, "Out of memory\n");
        return 1;
    }

    if (fread(all_mels, sizeof(float), (size_t)N * sample_floats, fin) != (size_t)N * sample_floats) {
        fprintf(stderr, "Unexpected EOF reading features\n");
        return 1;
    }
    fclose(fin);

    /* 1. Verify causality (future leakage) & 10-frame streaming equivalence on first 32 samples */
    int check_n = (N < 32) ? N : 32;
    float max_stream_diff = 0.0f;
    float max_future_leak = 0.0f;
    for (int i = 0; i < check_n; ++i) {
        const float *mel = &all_mels[(size_t)i * sample_floats];
        float l_full[CM_NUM_CLASSES_H];
        float l_stream[CM_NUM_CLASSES_H];
        cm_forward_full(mel, l_full);
        cm_forward_stream(mel, 10, l_stream);
        for (int k = 0; k < CM_NUM_CLASSES_H; ++k) {
            float d = fabsf(l_full[k] - l_stream[k]);
            if (d > max_stream_diff) max_stream_diff = d;
        }

        /* Future leakage test: corrupt frames 50..100, check encoded frames 0..49 stay identical */
        float mel_corrupt[CM_N_MELS_H * CM_FRAMES_H];
        memcpy(mel_corrupt, mel, sample_floats * sizeof(float));
        for (int f = 0; f < CM_N_MELS_H; ++f) {
            for (int t = 50; t < CM_FRAMES_H; ++t) {
                mel_corrupt[f * CM_FRAMES_H + t] = 99.0f;
            }
        }
        cm_state_t st1, st2;
        float enc1[CM_WIDTH_H * CM_FRAMES_H], enc2[CM_WIDTH_H * CM_FRAMES_H];
        cm_state_reset(&st1);
        cm_state_reset(&st2);
        cm_encode_step(mel, CM_FRAMES_H, &st1, enc1);
        cm_encode_step(mel_corrupt, CM_FRAMES_H, &st2, enc2);
        for (int c = 0; c < CM_WIDTH_H; ++c) {
            for (int t = 0; t < 50; ++t) {
                float d = fabsf(enc1[c * CM_FRAMES_H + t] - enc2[c * CM_FRAMES_H + t]);
                if (d > max_future_leak) max_future_leak = d;
            }
        }
    }

    /* 2. Benchmark 10-frame streaming encoder step (1,000 steps) */
    const int stream_iters = 1000;
    double stream_step_ms[1000];
    float chunk10[CM_N_MELS_H * 10];
    float enc10[CM_WIDTH_H * 10];
    for (int f = 0; f < CM_N_MELS_H; ++f) {
        memcpy(&chunk10[f * 10], &all_mels[f * CM_FRAMES_H], 10 * sizeof(float));
    }
    cm_state_t st_bench;
    cm_state_reset(&st_bench);
    for (int w = 0; w < 50; ++w) cm_encode_step(chunk10, 10, &st_bench, enc10);
    for (int it = 0; it < stream_iters; ++it) {
        double t0 = now_ms();
        cm_encode_step(chunk10, 10, &st_bench, enc10);
        stream_step_ms[it] = now_ms() - t0;
    }
    qsort(stream_step_ms, (size_t)stream_iters, sizeof(double), cmp_double);

    /* 3. Run full evaluation on all N samples with per-sample timing */
    double t_total_start = now_ms();
    for (int i = 0; i < N; ++i) {
        const float *mel = &all_mels[(size_t)i * sample_floats];
        float *out_l = &all_logits[(size_t)i * CM_NUM_CLASSES_H];
        double t0 = now_ms();
        cm_forward_full(mel, out_l);
        lat_full_ms[i] = now_ms() - t0;
    }
    double t_total_ms = now_ms() - t_total_start;

    qsort(lat_full_ms, (size_t)N, sizeof(double), cmp_double);
    double p50_full = lat_full_ms[N / 2];
    double p95_full = lat_full_ms[(int)(N * 0.95)];
    double mean_full = t_total_ms / (double)N;

    double p50_step = stream_step_ms[stream_iters / 2];
    double p95_step = stream_step_ms[(int)(stream_iters * 0.95)];

    printf("N=%d\n", N);
    printf("max_stream_diff=%.8e\n", max_stream_diff);
    printf("max_future_leak=%.8e\n", max_future_leak);
    printf("state_struct_bytes=%u\n", (unsigned)sizeof(cm_state_t));
    printf("full_mean_ms=%.4f full_p50_ms=%.4f full_p95_ms=%.4f total_s=%.3f\n",
           mean_full, p50_full, p95_full, t_total_ms / 1000.0);
    printf("stream_10f_p50_ms=%.4f stream_10f_p95_ms=%.4f\n", p50_step, p95_step);

    FILE *fout = fopen(argv[2], "wb");
    if (!fout) {
        fprintf(stderr, "Cannot open output file: %s\n", argv[2]);
        return 1;
    }
    fwrite(&N, sizeof(int32_t), 1, fout);
    fwrite(all_logits, sizeof(float), (size_t)N * (size_t)CM_NUM_CLASSES_H, fout);
    fclose(fout);

    free(all_mels);
    free(all_logits);
    free(lat_full_ms);
    return 0;
}
