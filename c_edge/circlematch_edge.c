/* Pure C99 Streaming Edge Inference Engine for CausalCircleMatch-D16 (INT8 + LUT-8bit).
 * Exact bit-compatible C99 port of QuantizedCausalCircleMatch (Branch C).
 * - Zero malloc, zero complex.h, zero external libraries (only C99 stdlib + libm).
 * - Causal left-padded convolutions with 448-element static state buffer.
 * - Per-channel INT8 weights + calibrated per-tensor INT8 activations + Real LUT-8bit sin/cos.
 */

#include "circlematch_edge.h"
#include "weights_int8.h"

#include <math.h>
#include <string.h>

#define CM_TILE_T 16

const char * const CM_LABELS[CM_NUM_CLASSES_H] = {
    "unknown", "silence", "yes", "no", "up", "down",
    "left", "right", "on", "off", "stop", "go"
};

static inline float cm_quant_sym(float x, float scale) {
    float q = nearbyintf(x / scale);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    return q * scale;
}

static inline float cm_leaky(float x) {
    return (x >= 0.0f) ? x : (x * CM_LEAKY_SLOPE);
}

static inline float cm_silu(float x) {
    return x / (1.0f + expf(-x));
}

void cm_state_reset(cm_state_t *st) {
    memset(st, 0, sizeof(cm_state_t));
}

static void cm_causal_conv1d_dw5_step(
    const float *in,   /* [8, T] */
    int T,
    float *state,      /* [8, 4] */
    const int8_t *w,   /* [8, 5] */
    const float *w_s,  /* [8] */
    const float *b,    /* [8] */
    float act_scale,
    float *out         /* [8, T] */
) {
    float comb[8 * (4 + CM_TILE_T)];
    const int L = 4 + T;
    for (int c = 0; c < 8; ++c) {
        memcpy(&comb[c * L], &state[c * 4], 4 * sizeof(float));
        memcpy(&comb[c * L + 4], &in[c * T], (size_t)T * sizeof(float));
        memcpy(&state[c * 4], &comb[c * L + T], 4 * sizeof(float));
    }
    for (int c = 0; c < 8; ++c) {
        const float ws = w_s[c];
        const float bias = b[c];
        const int8_t *wc = &w[c * 5];
        const float *xc = &comb[c * L];
        for (int t = 0; t < T; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < 5; ++k) {
                acc += ((float)wc[k] * ws) * xc[t + k];
            }
            out[c * T + t] = cm_quant_sym(acc + bias, act_scale);
        }
    }
}

static void cm_conv1d_pw8_act(
    const float *in,   /* [8, T] */
    int T,
    const int8_t *w,   /* [8, 8] */
    const float *w_s,  /* [8] */
    const float *b,    /* [8] */
    float act_scale,
    float *out         /* [8, T] */
) {
    for (int oc = 0; oc < 8; ++oc) {
        const float ws = w_s[oc];
        const float bias = b[oc];
        const int8_t *wo = &w[oc * 8];
        for (int t = 0; t < T; ++t) {
            float acc = 0.0f;
            for (int ic = 0; ic < 8; ++ic) {
                acc += ((float)wo[ic] * ws) * in[ic * T + t];
            }
            out[oc * T + t] = cm_leaky(cm_quant_sym(acc + bias, act_scale));
        }
    }
}

static void cm_encode_tile(const float *tile_mel, int T, cm_state_t *st, float *out_enc) {
    /* Static-size stack buffers bounded by CM_TILE_T = 16 (~14 KB peak stack) */
    float in_comb[32 * (2 + CM_TILE_T)];
    float fe_comb[8 * 16 * (2 + CM_TILE_T)];
    float exp_dw_out[8 * 16 * CM_TILE_T];
    float exp_pw_out[16 * 16 * CM_TILE_T];
    float band_out[16 * CM_TILE_T];
    float lat_out[16 * CM_TILE_T];
    float dw_tmp[8 * CM_TILE_T];
    float pw_tmp[8 * CM_TILE_T];

    const int L2 = 2 + T;

    /* 1. in_quant + fe_conv (CausalConv2d 1->8, k=(5,3), s=(2,1), fpad=2, tpad=2) */
    for (int f = 0; f < 32; ++f) {
        memcpy(&in_comb[f * L2], &st->fe[f * 2], 2 * sizeof(float));
        for (int t = 0; t < T; ++t) {
            in_comb[f * L2 + 2 + t] = cm_quant_sym(tile_mel[f * T + t], CM_IN_QUANT_SCALE);
        }
        memcpy(&st->fe[f * 2], &in_comb[f * L2 + T], 2 * sizeof(float));
    }

    for (int oc = 0; oc < 8; ++oc) {
        const float ws = CM_FE_CONV_W_SCALE[oc];
        const float bias = CM_FE_CONV_B[oc];
        const int8_t *wo = &CM_FE_CONV_W[oc * 15];
        for (int mf = 0; mf < 16; ++mf) {
            const int base_f = mf * 2 - 2;
            float *dst = &fe_comb[(oc * 16 + mf) * L2 + 2];
            memcpy(&fe_comb[(oc * 16 + mf) * L2], &st->exp_dw[(oc * 16 + mf) * 2], 2 * sizeof(float));
            for (int t = 0; t < T; ++t) {
                float acc = 0.0f;
                for (int kf = 0; kf < 5; ++kf) {
                    int fi = base_f + kf;
                    if (fi >= 0 && fi < 32) {
                        const float *row = &in_comb[fi * L2 + t];
                        const int8_t *wk = &wo[kf * 3];
                        acc += ((float)wk[0] * ws) * row[0]
                             + ((float)wk[1] * ws) * row[1]
                             + ((float)wk[2] * ws) * row[2];
                    }
                }
                dst[t] = cm_leaky(cm_quant_sym(acc + bias, CM_FE_CONV_ACT_SCALE));
            }
            memcpy(&st->exp_dw[(oc * 16 + mf) * 2], &fe_comb[(oc * 16 + mf) * L2 + T], 2 * sizeof(float));
        }
    }

    /* 2. exp_dw (CausalConv2d 8->8 dw, k=(3,3), fpad=1, tpad=2) + LeakyReLU */
    for (int c = 0; c < 8; ++c) {
        const float ws = CM_EXP_DW_W_SCALE[c];
        const float bias = CM_EXP_DW_B[c];
        const int8_t *wc = &CM_EXP_DW_W[c * 9];
        for (int mf = 0; mf < 16; ++mf) {
            for (int t = 0; t < T; ++t) {
                float acc = 0.0f;
                for (int kf = 0; kf < 3; ++kf) {
                    int fi = mf + kf - 1;
                    if (fi >= 0 && fi < 16) {
                        const float *row = &fe_comb[(c * 16 + fi) * L2 + t];
                        const int8_t *wk = &wc[kf * 3];
                        acc += ((float)wk[0] * ws) * row[0]
                             + ((float)wk[1] * ws) * row[1]
                             + ((float)wk[2] * ws) * row[2];
                    }
                }
                exp_dw_out[(c * 16 + mf) * T + t] = cm_leaky(cm_quant_sym(acc + bias, CM_EXP_DW_ACT_SCALE));
            }
        }
    }

    /* 3. exp_pw (Conv2d 8->16, k=1) + LeakyReLU */
    for (int oc = 0; oc < 16; ++oc) {
        const float ws = CM_EXP_PW_W_SCALE[oc];
        const float bias = CM_EXP_PW_B[oc];
        const int8_t *wo = &CM_EXP_PW_W[oc * 8];
        for (int mf = 0; mf < 16; ++mf) {
            for (int t = 0; t < T; ++t) {
                float acc = 0.0f;
                for (int ic = 0; ic < 8; ++ic) {
                    acc += ((float)wo[ic] * ws) * exp_dw_out[(ic * 16 + mf) * T + t];
                }
                exp_pw_out[(oc * 16 + mf) * T + t] = cm_leaky(cm_quant_sym(acc + bias, CM_EXP_PW_ACT_SCALE));
            }
        }
    }

    /* 4. band_projection (Conv1d 256->16, groups=4) + LeakyReLU */
    for (int g = 0; g < 4; ++g) {
        for (int ol = 0; ol < 4; ++ol) {
            const int oc = g * 4 + ol;
            const float ws = CM_BAND_PROJ_W_SCALE[oc];
            const float bias = CM_BAND_PROJ_B[oc];
            const int8_t *wo = &CM_BAND_PROJ_W[oc * 64];
            for (int t = 0; t < T; ++t) {
                float acc = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    const int8_t *wcb = &wo[c * 4];
                    for (int bw = 0; bw < 4; ++bw) {
                        int mf = g * 4 + bw;
                        acc += ((float)wcb[bw] * ws) * exp_pw_out[(c * 16 + mf) * T + t];
                    }
                }
                band_out[oc * T + t] = cm_leaky(cm_quant_sym(acc + bias, CM_BAND_PROJ_ACT_SCALE));
            }
        }
    }

    /* 5. latent_projection (Conv1d 16->16) + LeakyReLU */
    for (int oc = 0; oc < 16; ++oc) {
        const float ws = CM_LATENT_PROJ_W_SCALE[oc];
        const float bias = CM_LATENT_PROJ_B[oc];
        const int8_t *wo = &CM_LATENT_PROJ_W[oc * 16];
        for (int t = 0; t < T; ++t) {
            float acc = 0.0f;
            for (int ic = 0; ic < 16; ++ic) {
                acc += ((float)wo[ic] * ws) * band_out[ic * T + t];
            }
            lat_out[oc * T + t] = cm_leaky(cm_quant_sym(acc + bias, CM_LATENT_PROJ_ACT_SCALE));
        }
    }

    /* 6. Lifting Block 0 */
    float *a = &lat_out[0];
    float *b = &lat_out[8 * T];
    cm_causal_conv1d_dw5_step(b, T, st->blk0_p, CM_BLK0_P_DW_W, CM_BLK0_P_DW_W_SCALE, CM_BLK0_P_DW_B, CM_BLK0_P_DW_ACT_SCALE, dw_tmp);
    cm_conv1d_pw8_act(dw_tmp, T, CM_BLK0_P_PW_W, CM_BLK0_P_PW_W_SCALE, CM_BLK0_P_PW_B, CM_BLK0_P_PW_ACT_SCALE, pw_tmp);
    for (int i = 0; i < 8 * T; ++i) a[i] += CM_UPDATE_SCALE * pw_tmp[i];

    cm_causal_conv1d_dw5_step(a, T, st->blk0_u, CM_BLK0_U_DW_W, CM_BLK0_U_DW_W_SCALE, CM_BLK0_U_DW_B, CM_BLK0_U_DW_ACT_SCALE, dw_tmp);
    cm_conv1d_pw8_act(dw_tmp, T, CM_BLK0_U_PW_W, CM_BLK0_U_PW_W_SCALE, CM_BLK0_U_PW_B, CM_BLK0_U_PW_ACT_SCALE, pw_tmp);
    for (int i = 0; i < 8 * T; ++i) b[i] += CM_UPDATE_SCALE * pw_tmp[i];

    for (int i = 0; i < 16 * T; ++i) lat_out[i] = cm_quant_sym(lat_out[i], CM_BLK0_OUT_SCALE);

    /* 7. Lifting Block 1 */
    cm_causal_conv1d_dw5_step(b, T, st->blk1_p, CM_BLK1_P_DW_W, CM_BLK1_P_DW_W_SCALE, CM_BLK1_P_DW_B, CM_BLK1_P_DW_ACT_SCALE, dw_tmp);
    cm_conv1d_pw8_act(dw_tmp, T, CM_BLK1_P_PW_W, CM_BLK1_P_PW_W_SCALE, CM_BLK1_P_PW_B, CM_BLK1_P_PW_ACT_SCALE, pw_tmp);
    for (int i = 0; i < 8 * T; ++i) a[i] += CM_UPDATE_SCALE * pw_tmp[i];

    cm_causal_conv1d_dw5_step(a, T, st->blk1_u, CM_BLK1_U_DW_W, CM_BLK1_U_DW_W_SCALE, CM_BLK1_U_DW_B, CM_BLK1_U_DW_ACT_SCALE, dw_tmp);
    cm_conv1d_pw8_act(dw_tmp, T, CM_BLK1_U_PW_W, CM_BLK1_U_PW_W_SCALE, CM_BLK1_U_PW_B, CM_BLK1_U_PW_ACT_SCALE, pw_tmp);
    for (int i = 0; i < 8 * T; ++i) b[i] += CM_UPDATE_SCALE * pw_tmp[i];

    for (int i = 0; i < 16 * T; ++i) out_enc[i] = cm_quant_sym(lat_out[i], CM_BLK1_OUT_SCALE);
}

void cm_encode_step(const float *chunk_mel, int T_chunk, cm_state_t *st, float *out_enc) {
    float tile_in[32 * CM_TILE_T];
    float tile_out[16 * CM_TILE_T];
    int offset = 0;
    while (offset < T_chunk) {
        int T = T_chunk - offset;
        if (T > CM_TILE_T) T = CM_TILE_T;
        for (int f = 0; f < 32; ++f) {
            memcpy(&tile_in[f * T], &chunk_mel[f * T_chunk + offset], (size_t)T * sizeof(float));
        }
        cm_encode_tile(tile_in, T, st, tile_out);
        for (int c = 0; c < 16; ++c) {
            memcpy(&out_enc[c * T_chunk + offset], &tile_out[c * T], (size_t)T * sizeof(float));
        }
        offset += T;
    }
}

static float cm_logsumexp(const float *v, int n) {
    float mx = v[0];
    for (int i = 1; i < n; ++i) {
        if (v[i] > mx) mx = v[i];
    }
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += expf(v[i] - mx);
    }
    return mx + logf(s);
}

int cm_classify_encoded(const float *enc_16x101, float *out_logits) {
    /* 1. state_norm (folded affine) + SiLU + L2-norm + embed_quant -> emb[16, 101] */
    float emb[16 * CM_FRAMES];
    for (int t = 0; t < CM_FRAMES; ++t) {
        float tmp[16];
        float norm2 = 0.0f;
        for (int d = 0; d < 16; ++d) {
            float v = cm_silu(enc_16x101[d * CM_FRAMES + t] * CM_STATE_NORM_A[d] + CM_STATE_NORM_B[d]);
            tmp[d] = v;
            norm2 += v * v;
        }
        float inv_norm = 1.0f / (sqrtf(norm2) > 1e-6f ? sqrtf(norm2) : 1e-6f);
        for (int d = 0; d < 16; ++d) {
            emb[d * CM_FRAMES + t] = cm_quant_sym(tmp[d] * inv_norm, CM_EMBED_QUANT_SCALE);
        }
    }

    const float log_frames = logf((float)CM_FRAMES);
    const float inv_temp = 1.0f / CM_PATH_TEMP;
    const int width = CM_FRAMES - CM_NUM_STATES + 1; /* 97 */
    /* log(C(101, 5)) = lgamma(102) - lgamma(6) - lgamma(97) */
    const float log_path_count = lgammaf((float)(CM_FRAMES + 1))
                               - lgammaf((float)(CM_NUM_STATES + 1))
                               - lgammaf((float)(CM_FRAMES - CM_NUM_STATES + 1));

    int best_k = 0;
    float best_logit = -1e30f;

    /* Process class-by-class to minimize RAM footprint (only 1 class buffer at a time) */
    float em[CM_NUM_STATES * CM_FRAMES];
    float dp_score[CM_FRAMES];
    float dp_prefix[CM_FRAMES];

    for (int k = 0; k < CM_NUM_CLASSES; ++k) {
        float strength[CM_NUM_STATES];
        float m_real[CM_NUM_STATES * CM_HARMONICS];
        float m_imag[CM_NUM_STATES * CM_HARMONICS];
        float m_mag[CM_NUM_STATES * CM_HARMONICS];

        /* Prototype matching + circular moments using Real Sin/Cos LUT-8bit */
        for (int m = 0; m < CM_NUM_STATES; ++m) {
            const int8_t *pq = &CM_PROTOS_Q[(k * CM_NUM_STATES + m) * 16];
            float *em_m = &em[m * CM_FRAMES];
            float mx = -1e30f;
            for (int t = 0; t < CM_FRAMES; ++t) {
                float dot = 0.0f;
                for (int d = 0; d < 16; ++d) {
                    dot += emb[d * CM_FRAMES + t] * ((float)pq[d] * CM_LUT_SCALE);
                }
                float val = CM_LOGIT_SCALE * dot;
                em_m[t] = val;
                if (val > mx) mx = val;
            }
            /* logsumexp for strength + softmax for locations */
            float sum_exp = 0.0f;
            for (int t = 0; t < CM_FRAMES; ++t) {
                sum_exp += expf(em_m[t] - mx);
            }
            strength[m] = (mx + logf(sum_exp)) - log_frames;

            /* Real LUT circular moments (h = 0, 1) */
            float inv_sum = 1.0f / sum_exp;
            for (int h = 0; h < CM_HARMONICS; ++h) {
                const int8_t *clut = &CM_COS_LUT[h * CM_FRAMES];
                const int8_t *slut = &CM_SIN_LUT[h * CM_FRAMES];
                float mr = 0.0f, mi = 0.0f;
                for (int t = 0; t < CM_FRAMES; ++t) {
                    float w_loc = expf(em_m[t] - mx) * inv_sum;
                    mr += w_loc * ((float)clut[t] * CM_LUT_SCALE);
                    mi += w_loc * ((float)slut[t] * CM_LUT_SCALE);
                }
                m_real[m * CM_HARMONICS + h] = mr;
                m_imag[m * CM_HARMONICS + h] = mi;
                m_mag[m * CM_HARMONICS + h] = sqrtf(mr * mr + mi * mi + 1e-12f);
            }
        }

        /* Adjacent cross moments (h = 0): z_{m+1} * conj(z_m) */
        float cross_real[CM_NUM_STATES - 1];
        float cross_imag[CM_NUM_STATES - 1];
        for (int m = 0; m < CM_NUM_STATES - 1; ++m) {
            float r0 = m_real[m * CM_HARMONICS];
            float i0 = m_imag[m * CM_HARMONICS];
            float r1 = m_real[(m + 1) * CM_HARMONICS];
            float i1 = m_imag[(m + 1) * CM_HARMONICS];
            cross_real[m] = r1 * r0 + i1 * i0;
            cross_imag[m] = i1 * r0 - r1 * i0;
        }

        /* Banded Ordered-Path DP */
        for (int j = 0; j < width; ++j) {
            dp_score[j] = em[j] * inv_temp;
        }
        for (int s = 1; s < CM_NUM_STATES; ++s) {
            /* logcumsumexp(dp_score) */
            float running = dp_score[0];
            dp_prefix[0] = running;
            for (int j = 1; j < width; ++j) {
                float v = dp_score[j];
                if (v > running) {
                    running = v + log1pf(expf(running - v));
                } else {
                    running = running + log1pf(expf(v - running));
                }
                dp_prefix[j] = running;
            }
            const float *em_s = &em[s * CM_FRAMES + s];
            for (int j = 0; j < width; ++j) {
                dp_score[j] = dp_prefix[j] + em_s[j] * inv_temp;
            }
        }
        float log_part = cm_logsumexp(dp_score, width);
        float path_score = (CM_PATH_TEMP / (float)CM_NUM_STATES) * (log_part - log_path_count);

        /* Assemble 24-dim descriptor & score */
        float desc[CM_DESC_DIM];
        int idx = 0;
        for (int m = 0; m < CM_NUM_STATES; ++m) desc[idx++] = strength[m];
        for (int m = 0; m < CM_NUM_STATES * CM_HARMONICS; ++m) desc[idx++] = m_mag[m];
        for (int m = 0; m < CM_NUM_STATES - 1; ++m) desc[idx++] = cross_real[m];
        for (int m = 0; m < CM_NUM_STATES - 1; ++m) desc[idx++] = cross_imag[m];
        desc[idx++] = path_score;

        float logit = CM_PHASE_B + CM_KW_BIAS[k];
        for (int i = 0; i < CM_DESC_DIM; ++i) {
            logit += ((float)CM_PHASE_W[i] * CM_PHASE_W_SCALE) * desc[i];
        }
        out_logits[k] = logit;
        if (logit > best_logit) {
            best_logit = logit;
            best_k = k;
        }
    }

    return best_k;
}

int cm_forward_full(const float *mel_32x101, float *out_logits) {
    cm_state_t st;
    float enc[16 * CM_FRAMES];
    cm_state_reset(&st);
    cm_encode_step(mel_32x101, CM_FRAMES, &st, enc);
    return cm_classify_encoded(enc, out_logits);
}

int cm_forward_stream(const float *mel_32x101, int chunk_size, float *out_logits) {
    cm_state_t st;
    float enc[16 * CM_FRAMES];
    float chunk_in[32 * CM_FRAMES];
    float chunk_out[16 * CM_FRAMES];
    cm_state_reset(&st);

    int pos = 0;
    while (pos < CM_FRAMES) {
        int T = CM_FRAMES - pos;
        if (T > chunk_size) T = chunk_size;
        for (int f = 0; f < 32; ++f) {
            memcpy(&chunk_in[f * T], &mel_32x101[f * CM_FRAMES + pos], (size_t)T * sizeof(float));
        }
        cm_encode_step(chunk_in, T, &st, chunk_out);
        for (int c = 0; c < 16; ++c) {
            memcpy(&enc[c * CM_FRAMES + pos], &chunk_out[c * T], (size_t)T * sizeof(float));
        }
        pos += T;
    }
    return cm_classify_encoded(enc, out_logits);
}
