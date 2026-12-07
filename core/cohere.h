/* Cohere Transcribe 2's working memory, and the passes that use it.
 * Internal: the public interface is at the end of pktito.h, and
 * docs/COHERE.md says what was measured.
 *
 * Audio takes Parakeet's road as far as the features (core/mel.c). The
 * encoder is a FastConformer too, with other parts in the same places
 * (core/cohere_encoder.c), and gives a vector each 80 ms. Where Parakeet's
 * decoder then walks those frames once with a state of fixed size, this
 * one is a small Transformer that reads all of them through
 * cross-attention at every token it writes, starting from a prompt that
 * names the language and the style (core/cohere_decoder.c). core/cohere.c
 * is a recording's chunks and the text.
 */
#ifndef PK_COHERE_H
#define PK_COHERE_H

#include "model.h"
#include "pool.h"

/* Activations are int8 in blocks of this many inputs, as Parakeet's
 * encoder's are (README, "Why int8") */
#define CO_QB 32
/* Encoder frames an item of the subsampling makes, and queries an item of
 * an attention takes */
#define CO_SUB_BLOCK 16
#define CO_ATT_BLOCK 16
/* The longest chunk, in seconds: the checkpoint's own (max_audio_clip_s) */
#define CO_MAX_CHUNK_S 35

typedef struct {
    float  *mel;               /* pk_mel_block's scratch */
    float  *s1, *s2, *s3, *s4; /* the subsampling's stages for an item, channel-last */
    int8_t *aq;                /* and its int8 activations */
    float  *ad;
    float  *sc;                /* an attention head's scores for a block of queries */
    size_t  sc_cap;
} co_thread;

struct pk_cohere {
    const pk_model *m;
    const pk_coherew *w;
    pk_pool *pool;
    int nth;
    co_thread *tws;
    pk_cohere_times times;

    /* the features */
    float *y, *feat;
    const float **win;
    size_t y_cap, feat_cap, win_cap;

    /* the encoder: every buffer T frames of what its name's comment says */
    float *ebuf;
    size_t ebuf_cap;
    float *s5;                 /* [C * n_mels / 8]: the subsampling, before its projection */
    float *x, *n, *r;          /* [D]: the stream, its norm, a product to add to it */
    float *g, *u;              /* [ff_dim], [max(ff_dim, 2D)]: gate, up; the GLU's input */
    float *q, *k, *v, *o;      /* [D] */
    float *kp, *vp;            /* the keys and values as pk_k_gemm_f32's panels */
    float *rc, *rs;            /* [dk / 2]: each frame's rotation */
    uint32_t A;                /* frames the last encode made, in x */

    /* int8 activations, one set live at a time */
    int8_t *aq;
    float *ad;
    size_t aq_cap, ad_cap;

    /* the decoder: every buffer T tokens of its width */
    float *dbuf;
    size_t dbuf_cap;
    float *h, *dn, *dq, *dk, *dv, *da, *dg, *du, *dr, *drc, *drs;
    float *kc, *vc;            /* self-attention's keys and values of every token so far */
    size_t cache_cap;          /* tokens they hold */
    float *xb;                 /* [A][H]: the encoder's output at the decoder's width */
    float *xk, *xv;            /* [A][Q]: a layer's cross keys and values before the panels */
    float *ck, *cv;            /* every layer's, as panels */
    size_t cross_cap;          /* frames they hold */
    float *logits;
    size_t logits_cap;

    uint32_t *ids;
    size_t ids_cap;
    char *text;
    size_t text_cap;
};

/* A buffer of at least bytes, 64-byte aligned, its old contents gone: 0, or
 * -1 out of memory, with *p and *cap as they were. */
int co_grow(void **p, size_t *cap, size_t bytes);

/* x as int8 into c's buffers: T columns of n, column t at x + t xs. 0, or
 * -1 out of memory. */
int co_quantize(pk_cohere *c, pk_act *act, const float *x, size_t xs, uint32_t T, uint32_t n);

/* out[t os + r] = m x(t) + bias, over the pool. act is x as int8
 * (co_quantize), read where m is int8; x the floats, read where it is
 * float32. */
void co_product(pk_cohere *c, float *out, size_t os, const pk_mat *m, const float *bias,
                const pk_act *act, const float *x, size_t xs, uint32_t T);

/* The same on the calling thread, for T columns of its own (an item of the
 * subsampling's): aq and ad its room for them as int8 */
void co_product_here(float *out, size_t os, const pk_mat *m, const float *bias, const float *x,
                     size_t xs, uint32_t T, int8_t *aq, float *ad);

/* An RMS norm of T rows of n: out = x / sqrt(mean(x^2) + eps) * w, the sum
 * in backend/kernels.h's lanes. out may be x. */
void co_rms(float *out, const float *x, uint32_t n, const float *w, float eps);
void co_rms_rows(pk_cohere *c, float *out, const float *x, uint32_t T, uint32_t n, const float *w,
                 float eps);

/* A head's vector of HD, rotated to its position: c and s the cosines and
 * sines of the position times each of the HD / 2 frequencies */
void co_rotate(float *x, const float *c, const float *s, uint32_t HD);

/* dst[i] += src[i] */
void co_add(float *dst, const float *src, size_t n);

/* The features of x[0, n) into c->feat, [T][n_mels]: T, or -1 out of memory */
long co_mel(pk_cohere *c, const float *x, size_t n);

/* c->feat's T0 frames to c->x, [A][d_model]: 0, or -1 out of memory */
int co_encode(pk_cohere *c, uint32_t T0);

/* The encoder's output readied for the decoder: its cross-attention's keys
 * and values, every layer's. 0, or -1 out of memory. */
int co_cross(pk_cohere *c);

/* The decoder over the prompt's P tokens, then writing up to max_new into
 * c->ids, stopping before the end token: how many, or -1 out of memory. */
long co_generate(pk_cohere *c, const uint32_t *prompt, size_t P, size_t max_new);

/* How well the model, over prompt with ids[0, n - 1) after it, gives ids:
 * *sum the log probabilities, *flips the tokens it would have put another
 * in front of. n, or -1. */
long co_score(pk_cohere *c, const uint32_t *prompt, size_t P, const uint32_t *ids, size_t n,
              double *sum, size_t *flips);

#endif /* PK_COHERE_H */
