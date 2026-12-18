/* Pure C99 Streaming Edge Inference Engine for CausalCircleMatch-D16 (INT8 + LUT-8bit).
 * Zero dynamic allocation (no malloc), zero external dependencies, zero complex arithmetic.
 */
#ifndef CIRCLEMATCH_EDGE_H
#define CIRCLEMATCH_EDGE_H

#include <stdint.h>

#define CM_NUM_CLASSES_H 12
#define CM_N_MELS_H      32
#define CM_FRAMES_H      101
#define CM_WIDTH_H       16
#define CM_STATE_ELEMS   448

typedef struct {
    float fe[1 * 32 * 2];      /* 64  */
    float exp_dw[8 * 16 * 2];  /* 256 */
    float blk0_p[8 * 4];       /* 32  */
    float blk0_u[8 * 4];       /* 32  */
    float blk1_p[8 * 4];       /* 32  */
    float blk1_u[8 * 4];       /* 32  */
} cm_state_t;

/* Reset causal streaming state buffer to zero. */
void cm_state_reset(cm_state_t *st);

/* Encode a causal chunk of T_chunk log-Mel frames [32, T_chunk] (row-major: mel * T_chunk + t)
 * into out_enc [16, T_chunk] (row-major: ch * T_chunk + t), updating causal state st in place.
 * Supports any T_chunk >= 1 (internally tiled to keep scratch RAM small).
 */
void cm_encode_step(const float *chunk_mel, int T_chunk, cm_state_t *st, float *out_enc);

/* Run Circular Temporal Statistics head (Real Sin/Cos LUT-8bit, no complex numbers)
 * on encoded 101-frame window [16, 101]. Writes 12 logits and returns argmax class (0..11).
 */
int cm_classify_encoded(const float *enc_16x101, float *out_logits);

/* Full 101-frame inference (single-shot causal). Returns argmax class (0..11). */
int cm_forward_full(const float *mel_32x101, float *out_logits);

/* Streaming inference in steps of chunk_size frames (e.g., 10 frames/step).
 * Mathematically equivalent to cm_forward_full (zero future leakage).
 */
int cm_forward_stream(const float *mel_32x101, int chunk_size, float *out_logits);

/* Exported class names for GSC v2 (12 classes). */
extern const char * const CM_LABELS[CM_NUM_CLASSES_H];

#endif /* CIRCLEMATCH_EDGE_H */
