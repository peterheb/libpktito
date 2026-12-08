/* Cohere Transcribe 2's decoder: a small Transformer that writes the
 * transcript a token at a time, reading the encoder's frames at each.
 *
 * transformers' CohereAsrV2Decoder. A layer:
 *
 *   x = rms(h)                                          self-attention
 *   q = norm(Q x) a head, k = norm(K x) a head, v = V x
 *   q, k rotated by their token's position (RoPE)
 *   h = h + O softmax(q k' / sqrt(HD)) v                keys at or before q
 *
 *   x = rms(h)                                          cross-attention
 *   q = norm(Q x) a head; k = norm(K e) a head, v = V e over the encoder's
 *   frames e, at the decoder's width (the bridge); no rotation
 *   h = h + O softmax(q k' / sqrt(HD)) v                every frame
 *
 *   x = rms(h)                                          feed-forward
 *   h = h + Down (silu(Gate x) * Up x)
 *
 * and after the last, rms(h) through the head, which is the embedding's own
 * matrix. Self-attention has half as many key heads as query heads: two
 * neighbouring query heads read one (grouped-query attention).
 *
 * Two caches make a token cost one column through the weights. The
 * cross-attention's keys and values depend on the audio alone, so they are
 * computed once a chunk, every layer's (co_cross). The self-attention's of
 * every token so far are kept and a new token's appended. Both lie as
 * pk_k_gemm_f32 wants its operands, so the attention's two products read
 * them in place, for a head h of layer l (KH key heads of self-attention,
 * QH of cross, n tokens or frames of room, n16 that rounded up to 16):
 *
 *   key (j, dim d)     (l heads + h) n16 HD + ((j / 16) HD + d) 16 + j % 16
 *   value (j, dim d)   (l heads + h) n HD   + ((d / 16) n + j) 16 + d % 16
 *
 * At nano's 4 layers, 4 key heads of 128 and 512 tokens that is 8.4 MB of
 * self-attention, and at 35 s (438 frames) 14.4 MB of cross: the decoder's
 * memory is bounded by the file's max_tokens and the chunk's length, where
 * a transducer's is a state of fixed size.
 */
#include "cohere.h"
#include "kernels.h"
#include "os.h"
#include "vmath.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint32_t min32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static size_t up16z(size_t x) { return (x + 15) & ~(size_t)15; }

/* A head's keys and values, n of them from the rows at k and v (a row
 * stride apart, the head's HD at each), into panels that hold cap */
static void to_panels(float *kp, float *vp, size_t cap, const float *k, const float *v, size_t stride,
                      size_t first, size_t n, uint32_t HD) {
    for (size_t i = 0; i < n; i++) {
        const size_t j = first + i;
        const float *kr = k + i * stride, *vr = v + i * stride;
        for (uint32_t d = 0; d < HD; d++) {
            kp[((j / 16) * HD + d) * 16 + j % 16] = kr[d];
            vp[((size_t)(d / 16) * cap + j) * 16 + d % 16] = vr[d];
        }
    }
}

/* ------------------------------------------------------ cross-attention --- */

typedef struct { pk_cohere *c; const pk_co_att *L; uint32_t l; } cross_job;

/* Frame t's cross keys, normed a head, and its values, into layer l's panels */
static void cross_item(void *arg, int it, int th) {
    (void)th;
    cross_job *j = arg;
    pk_cohere *c = j->c;
    const pk_coherew *w = c->w;
    const uint32_t HD = w->HD, QH = w->QH, Q = QH * HD;
    const size_t t = (size_t)it, cap = c->cross_cap;
    for (uint32_t h = 0; h < QH; h++) {
        float *k = c->xk + t * Q + h * HD;
        co_rms(k, k, HD, j->L->kn, w->dec_rms_eps);
        to_panels(c->ck + ((size_t)j->l * QH + h) * up16z(cap) * HD, c->cv + ((size_t)j->l * QH + h) * cap * HD,
                  cap, k, c->xv + t * Q + h * HD, 0, t, 1, HD);
    }
}

int co_cross(pk_cohere *c) {
    const pk_coherew *w = c->w;
    const uint32_t A = c->A, H = w->H, HD = w->HD, QH = w->QH, Q = QH * HD, D = c->m->d_model;
    const size_t per = (size_t)w->dec_layers * QH * HD;
    pk_act a;
    if (A > c->cross_cap || !c->ck) {
        free(c->ck), free(c->cv), free(c->xb);
        const size_t cap = up16z(A);
        c->ck = co_alloc(per * cap * sizeof(float));
        c->cv = co_alloc(per * cap * sizeof(float));
        c->xb = co_alloc(cap * ((size_t)H + 2 * Q) * sizeof(float));
        c->cross_cap = c->ck && c->cv && c->xb ? cap : 0;
        if (!c->cross_cap)
            return -1;
        c->xk = c->xb + cap * H;
        c->xv = c->xk + cap * Q;
    }
    /* a key panel's rows past A are read by the scores' product and by
     * nothing after it: zeros */
    memset(c->ck, 0, per * c->cross_cap * sizeof(float));
    if (co_quantize(c, &a, c->x, D, A, D))
        return -1;
    co_product(c, c->xb, H, &w->bridge, NULL, &a, c->x, D, A);
    if (co_quantize(c, &a, c->xb, H, A, H))
        return -1;
    for (uint32_t l = 0; l < w->dec_layers; l++) {
        const pk_co_att *L = &w->dl[l].cross;
        co_product(c, c->xk, Q, &L->k, NULL, &a, c->xb, H, A);
        co_product(c, c->xv, Q, &L->v, NULL, &a, c->xb, H, A);
        cross_job j = { c, L, l };
        pk_pool_run(c->pool, cross_item, &j, (int)A);
    }
    return 0;
}

/* --------------------------------------------------------------- a layer --- */

typedef struct { pk_cohere *c; const pk_co_dec *L; uint32_t l, T; size_t pos; int cross; } att_job;

/* Token t's self-attention queries and keys: normed a head, rotated, the
 * keys and values kept */
static void kv_item(void *arg, int it, int th) {
    (void)th;
    att_job *j = arg;
    pk_cohere *c = j->c;
    const pk_coherew *w = c->w;
    const uint32_t t = (uint32_t)it, HD = w->HD, QH = w->QH, KH = w->KH, half = HD / 2;
    const size_t cap = c->cache_cap;
    const float *rc = c->drc + (size_t)t * half, *rs = c->drs + (size_t)t * half;
    for (uint32_t h = 0; h < QH; h++) {
        float *q = c->dq + (size_t)t * QH * HD + h * HD;
        co_rms(q, q, HD, j->L->self.qn, w->dec_rms_eps);
        co_rotate(q, rc, rs, HD);
    }
    for (uint32_t h = 0; h < KH; h++) {
        float *k = c->dk + (size_t)t * KH * HD + h * HD;
        co_rms(k, k, HD, j->L->self.kn, w->dec_rms_eps);
        co_rotate(k, rc, rs, HD);
        to_panels(c->kc + ((size_t)j->l * KH + h) * up16z(cap) * HD, c->vc + ((size_t)j->l * KH + h) * cap * HD,
                  cap, k, c->dv + (size_t)t * KH * HD + h * HD, 0, j->pos + t, 1, HD);
    }
}

/* One query head over a block of tokens: self-attention, each seeing the
 * keys up to itself, or cross-attention, each seeing every frame */
static void att_item(void *arg, int it, int th) {
    att_job *j = arg;
    pk_cohere *c = j->c;
    const pk_coherew *w = c->w;
    const uint32_t HD = w->HD, QH = w->QH, Q = QH * HD;
    const uint32_t nb = (j->T + CO_ATT_BLOCK - 1) / CO_ATT_BLOCK;
    const uint32_t h = (uint32_t)it / nb, i0 = ((uint32_t)it % nb) * CO_ATT_BLOCK;
    const uint32_t nq = min32(CO_ATT_BLOCK, j->T - i0);
    const float scale = 1.0f / sqrtf((float)HD);
    const float *q = c->dq + (size_t)i0 * Q + h * HD;
    float *out = c->da + (size_t)i0 * Q + h * HD, *sc = c->tws[th].sc;
    if (j->cross) {
        const size_t cap = c->cross_cap, A = c->A, rows = up16z(A);
        const float *kp = c->ck + ((size_t)j->l * QH + h) * up16z(cap) * HD;
        const float *vp = c->cv + ((size_t)j->l * QH + h) * cap * HD;
        pk_k_gemm_f32(sc, rows, kp, HD, (uint32_t)rows, HD, q, Q, nq, NULL, 0, 0);
        for (uint32_t i = 0; i < nq; i++)
            pk_k_softmax(sc + (size_t)i * rows, (uint32_t)A, scale);
        pk_k_gemm_f32(out, Q, vp, (uint32_t)cap, HD, (uint32_t)A, sc, rows, nq, NULL, 0, 0);
    } else {
        const uint32_t KH = w->KH, kh = h / (QH / KH);
        const size_t cap = c->cache_cap, n1 = j->pos + i0 + nq, rows = up16z(n1);
        const float *kp = c->kc + ((size_t)j->l * KH + kh) * up16z(cap) * HD;
        const float *vp = c->vc + ((size_t)j->l * KH + kh) * cap * HD;
        pk_k_gemm_f32(sc, rows, kp, HD, (uint32_t)rows, HD, q, Q, nq, NULL, 0, 0);
        for (uint32_t i = 0; i < nq; i++) {
            float *s = sc + (size_t)i * rows;
            const size_t n = j->pos + i0 + i + 1;
            pk_k_softmax(s, (uint32_t)n, scale);
            for (size_t k = n; k < n1; k++)
                s[k] = 0;
        }
        pk_k_gemm_f32(out, Q, vp, (uint32_t)cap, HD, (uint32_t)n1, sc, rows, nq, NULL, 0, 0);
    }
}

typedef struct { pk_cohere *c; const float *qn; } qnorm_job;

/* Token t's cross-attention queries, normed a head */
static void qnorm_item(void *arg, int it, int th) {
    (void)th;
    qnorm_job *j = arg;
    const pk_coherew *w = j->c->w;
    for (uint32_t h = 0; h < w->QH; h++) {
        float *q = j->c->dq + ((size_t)it * w->QH + h) * w->HD;
        co_rms(q, q, w->HD, j->qn, w->dec_rms_eps);
    }
}

static void run(pk_cohere *c, pk_job_fn fn, void *arg, uint32_t items) {
    if (items == 1)
        fn(arg, 0, 0);
    else
        pk_pool_run(c->pool, fn, arg, (int)items);
}

static int layer(pk_cohere *c, uint32_t l, uint32_t T, size_t pos) {
    const pk_coherew *w = c->w;
    const pk_co_dec *L = &w->dl[l];
    const uint32_t H = w->H, P = w->P, HD = w->HD, Q = w->QH * HD, K = w->KH * HD;
    const uint32_t blocks = w->QH * ((T + CO_ATT_BLOCK - 1) / CO_ATT_BLOCK);
    pk_act a;

    if (co_rms_quantize(c, &a, c->dn, c->h, T, H, L->self.norm, w->dec_rms_eps))
        return -1;
    co_product(c, c->dq, Q, &L->self.q, NULL, &a, c->dn, H, T);
    co_product(c, c->dk, K, &L->self.k, NULL, &a, c->dn, H, T);
    co_product(c, c->dv, K, &L->self.v, NULL, &a, c->dn, H, T);
    att_job aj = { c, L, l, T, pos, 0 };
    run(c, kv_item, &aj, T);
    pk_pool_run(c->pool, att_item, &aj, (int)blocks);
    if (co_quantize(c, &a, c->da, Q, T, Q))
        return -1;
    co_product_add(c, c->h, c->dr, H, &L->self.o, NULL, &a, c->da, Q, T);

    if (co_rms_quantize(c, &a, c->dn, c->h, T, H, L->cross.norm, w->dec_rms_eps))
        return -1;
    co_product(c, c->dq, Q, &L->cross.q, NULL, &a, c->dn, H, T);
    qnorm_job qj = { c, L->cross.qn };
    run(c, qnorm_item, &qj, T);
    aj.cross = 1;
    pk_pool_run(c->pool, att_item, &aj, (int)blocks);
    if (co_quantize(c, &a, c->da, Q, T, Q))
        return -1;
    co_product_add(c, c->h, c->dr, H, &L->cross.o, NULL, &a, c->da, Q, T);

    if (co_rms_quantize(c, &a, c->dn, c->h, T, H, L->mlp_n, w->dec_rms_eps))
        return -1;
    co_product(c, c->dg, P, &L->gate, NULL, &a, c->dn, H, T);
    co_product(c, c->du, P, &L->up, NULL, &a, c->dn, H, T);
    pk_k_silu(c->dg, (size_t)T * P);
    for (size_t i = 0; i < (size_t)T * P; i++)
        c->dg[i] = c->dg[i] * c->du[i];
    if (co_quantize(c, &a, c->dg, P, T, P))
        return -1;
    co_product_add(c, c->h, c->dr, H, &L->down, NULL, &a, c->dg, P, T);
    return 0;
}

/* ----------------------------------------------------------- generation --- */

/* Room for a pass of T tokens, and a self-attention cache of the file's
 * max_tokens, made once */
static int room(pk_cohere *c, uint32_t T) {
    const pk_coherew *w = c->w;
    const uint32_t H = w->H, P = w->P, HD = w->HD, Q = w->QH * HD, K = w->KH * HD;
    const size_t unit = (size_t)H * 3 + Q * 2 + K * 2 + P * 2 + HD;
    if (co_grow((void **)&c->dbuf, &c->dbuf_cap, (size_t)T * unit * sizeof(float)))
        return -1;
    float *p = c->dbuf;
    c->h = p, p += (size_t)T * H;
    c->dn = p, p += (size_t)T * H;
    c->dr = p, p += (size_t)T * H;
    c->dq = p, p += (size_t)T * Q;
    c->da = p, p += (size_t)T * Q;
    c->dk = p, p += (size_t)T * K;
    c->dv = p, p += (size_t)T * K;
    c->dg = p, p += (size_t)T * P;
    c->du = p, p += (size_t)T * P;
    c->drc = p, p += (size_t)T * (HD / 2);
    c->drs = p;
    if (!c->kc) {
        const size_t cap = up16z(w->max_tokens), per = (size_t)w->dec_layers * w->KH * HD;
        c->kc = co_alloc(per * cap * sizeof(float));
        c->vc = co_alloc(per * cap * sizeof(float));
        if (!c->kc || !c->vc)
            return -1;
        memset(c->kc, 0, per * cap * sizeof(float));
        c->cache_cap = cap;
    }
    /* a block of queries' scores, over the tokens or the frames */
    const size_t most = c->cache_cap > up16z(c->A) ? c->cache_cap : up16z(c->A);
    for (int i = 0; i < c->nth; i++)
        if (co_grow((void **)&c->tws[i].sc, &c->tws[i].sc_cap, (size_t)CO_ATT_BLOCK * most * sizeof(float)))
            return -1;
    return 0;
}

/* Token r's row of the embedding: its float32, or its int8 times its scale */
static void embed_row(float *out, const pk_coherew *w, uint32_t r) {
    if (w->embedf) {
        memcpy(out, w->embedf + (size_t)r * w->H, w->H * sizeof *out);
        return;
    }
    const pk_q8 *e = &w->embed;
    const int8_t *panel = e->q + (size_t)(r / 16) * e->cols * 16;
    const float s = e->s[r];
    for (uint32_t k = 0; k < e->cols; k++)
        out[k] = (float)panel[((size_t)(k / 4) * 64) + (r % 16) * 4 + k % 4] * s;
}

/* T tokens, the first at position pos, through every layer: their
 * embeddings in c->h on entry */
static int pass(pk_cohere *c, uint32_t T, size_t pos) {
    const pk_coherew *w = c->w;
    const uint32_t half = w->HD / 2;
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t i = 0; i < half; i++)
            pk_sincosf((float)(pos + t) * w->dec_rope[i], &c->drs[(size_t)t * half + i],
                       &c->drc[(size_t)t * half + i]);
    for (uint32_t l = 0; l < w->dec_layers; l++)
        if (layer(c, l, T, pos))
            return -1;
    return 0;
}

/* The head over T rows of h, each through the final norm, into c->logits */
static int head(pk_cohere *c, const float *rows, uint32_t T) {
    const pk_coherew *w = c->w;
    pk_act a;
    if (co_grow((void **)&c->logits, &c->logits_cap, (size_t)T * w->V * sizeof(float)))
        return -1;
    if (co_rms_quantize(c, &a, c->dn, rows, T, w->H, w->dec_norm, w->dec_rms_eps))
        return -1;
    co_product(c, c->logits, w->V, &w->head, NULL, &a, c->dn, w->H, T);
    return 0;
}

static uint32_t argmax(const float *x, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return best;
}

static double median(double *t, uint32_t n) {
    for (uint32_t i = 1; i < n; i++)
        for (uint32_t j = i; j > 0 && t[j - 1] > t[j]; j--) {
            const double x = t[j];
            t[j] = t[j - 1];
            t[j - 1] = x;
        }
    return (t[(n - 1) / 2] + t[n / 2]) / 2;
}

/* Greedy, as transformers' generate is with this checkpoint's
 * generation_config: the likeliest token each time, until the end token or
 * max_new.
 *
 * A token's products are a few matrices read once each, and how many
 * threads read them fastest is the board's memory more than its cores: a
 * Pi 5's four A76s take 9.40 ms a token, two of them 7.35 and one 7.96,
 * where an M4 Pro's eight P cores take 0.51 for two's 0.78, a 12900HK's
 * six 1.57 for 2.08 and a 9950X's sixteen 1.07 for 1.23
 * (backend/neon-dp/CLIMB.md, 2026-12-08). So a transcriber's first tokens
 * race the two, CO_TOK_RACE each in turns of two, and the rest run on two
 * where two were quicker by CO_TOK_BY, a tenth: the Pi 5's are by a
 * fifth, and without the tenth a 9950X, whose threads are still waking in
 * a race's turns, chose two in two runs of three and lost its 13%. The
 * tokens are the same on any count. */
#define CO_TOK_BY 1.1
long co_generate(pk_cohere *c, const uint32_t *prompt, size_t P, size_t max_new) {
    const pk_coherew *w = c->w;
    if (!P || P + max_new > w->max_tokens)
        return -1;
    if (co_grow((void **)&c->ids, &c->ids_cap, (max_new + 1) * sizeof *c->ids) || room(c, (uint32_t)P))
        return -1;
    double t0 = pk_os_now();
    for (size_t i = 0; i < P; i++)
        embed_row(c->h + i * w->H, w, prompt[i]);
    if (pass(c, (uint32_t)P, 0) || head(c, c->h + (P - 1) * w->H, 1))
        return -1;
    c->times.prefill += pk_os_now() - t0;
    t0 = pk_os_now();
    size_t n = 0, pos = P;
    int rc = 0;
    if (c->nth <= 2)
        c->tok_wide = c->nth;
    pk_pool_set_active(c->pool, c->tok_wide ? c->tok_wide : c->nth);
    for (;;) {
        const uint32_t id = argmax(c->logits, w->V);
        if (id == w->tok_eos || n == max_new)
            break;
        c->ids[n++] = id;
        embed_row(c->h, w, id);
        /* the race: tokens in turns of two, on every thread and on two */
        const int side = (int)(n / 2) % 2, racing = !c->tok_wide && c->tok_n[side] < CO_TOK_RACE;
        if (!c->tok_wide)
            pk_pool_set_active(c->pool, side ? 2 : c->nth);
        const double s0 = racing ? pk_os_now() : 0;
        if ((rc = pass(c, 1, pos++) || head(c, c->h, 1)))
            break;
        if (racing)
            c->tok_took[side][c->tok_n[side]++] = pk_os_now() - s0;
        if (!c->tok_wide && c->tok_n[0] == CO_TOK_RACE && c->tok_n[1] == CO_TOK_RACE) {
            c->tok_wide = median(c->tok_took[1], CO_TOK_RACE) * CO_TOK_BY < median(c->tok_took[0], CO_TOK_RACE) ? 2 : c->nth;
            pk_pool_set_active(c->pool, c->tok_wide);
        }
    }
    pk_pool_set_active(c->pool, c->nth);
    if (rc)
        return -1;
    c->times.generate += pk_os_now() - t0;
    c->times.tokens += n;
    return (long)n;
}

long co_score(pk_cohere *c, const uint32_t *prompt, size_t P, const uint32_t *ids, size_t n,
              double *sum, size_t *flips) {
    const pk_coherew *w = c->w;
    const size_t T = P + n - 1;
    if (!n || !P || T > w->max_tokens || room(c, (uint32_t)T))
        return -1;
    for (size_t i = 0; i < T; i++)
        embed_row(c->h + i * w->H, w, i < P ? prompt[i] : ids[i - P]);
    if (pass(c, (uint32_t)T, 0))
        return -1;
    memmove(c->h, c->h + (P - 1) * w->H, n * w->H * sizeof(float));
    if (head(c, c->h, (uint32_t)n))
        return -1;
    *sum = 0;
    *flips = 0;
    for (size_t t = 0; t < n; t++) {
        const float *l = c->logits + t * w->V;
        const uint32_t best = argmax(l, w->V);
        double total = 0;
        for (uint32_t i = 0; i < w->V; i++)
            total += exp((double)l[i] - (double)l[best]);
        *sum += (double)l[ids[t]] - (double)l[best] - log(total);
        *flips += best != ids[t];
    }
    return (long)n;
}
