/* Cohere Transcribe 2 on pktito's engine: a chunk of audio to its tokens,
 * the tokens to text, and a recording as Silero's chunks. The encoder is
 * core/cohere_encoder.c, the decoder core/cohere_decoder.c; docs/COHERE.md
 * says what was measured against transformers' run of the checkpoint.
 */
#include "cohere.h"
#include "asr.h"
#include "env.h"
#include "kernels.h"
#include "mel.h"
#include "os.h"
#include "passes.h"
#include "pkf.h"
#ifdef PK_ANE
#include "ane.h"
#include <dispatch/dispatch.h>
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------- helpers --- */

void *co_alloc(size_t bytes) { return aligned_alloc(64, (bytes + 63) & ~(size_t)63); }

int co_grow(void **p, size_t *cap, size_t bytes) {
    if (bytes <= *cap && *p)
        return 0;
    void *q = co_alloc(bytes);
    if (!q)
        return -1;
    free(*p);
    *p = q;
    *cap = bytes;
    return 0;
}

static void co_pack_ensure(pk_cohere *c, uint32_t T, uint32_t n) {
    if (!pk_k_packs() || T < 16)
        return;
    const size_t cap = PK_PACKED_CAP(T, n);
    if (cap <= c->packed.cap)
        return;
    int8_t *x = co_alloc(cap);
    float *d = co_alloc((cap / 32) * sizeof(float));
    _Atomic unsigned char *st = co_alloc(cap / 512);
    if (!x || !d || !st) {
        free(x), free(d), free(st);
        return;
    }
    free(c->packed.x), free(c->packed.d), free(c->packed.st);
    c->packed.x = x;
    c->packed.d = d;
    c->packed.st = st;
    c->packed.cap = cap;
}

int co_quantize(pk_cohere *c, pk_act *act, const float *x, size_t xs, uint32_t T, uint32_t n) {
    if (co_grow((void **)&c->aq, &c->aq_cap, (size_t)T * n)
        || co_grow((void **)&c->ad, &c->ad_cap, (size_t)T * (n / CO_QB) * sizeof(float)))
        return -1;
    co_pack_ensure(c, T, n);
    act->q = c->aq;
    act->d = c->ad;
    pk_quantize_on(c->pool, act, x, xs, T, n, CO_QB);
    return 0;
}

int co_act(pk_cohere *c, pk_act *act, uint32_t T, uint32_t n) {
    if (co_grow((void **)&c->aq, &c->aq_cap, (size_t)T * n)
        || co_grow((void **)&c->ad, &c->ad_cap, (size_t)T * (n / CO_QB) * sizeof(float)))
        return -1;
    co_pack_ensure(c, T, n);
    act->q = c->aq;
    act->d = c->ad;
    act->n = n;
    act->qb = CO_QB;
    act->T = T;
    return 0;
}

void co_quantize_rows(const pk_act *act, const float *x, size_t xs, uint32_t t0, uint32_t nt) {
    pk_act sub = *act;
    sub.q += (size_t)t0 * sub.n;
    sub.d += (size_t)t0 * (sub.n / sub.qb);
    sub.T = nt;
    pk_k_quantize(&sub, x + t0 * xs, xs);
}

/* A float32 matrix's product: 64 of its rows over every column an item */
typedef struct {
    float *out;
    size_t os, xs;
    const pk_mat *m;
    const float *bias, *x;
    uint32_t T;
} f32_job;

static void f32_item(void *arg, int i, int th) {
    (void)th;
    f32_job *j = arg;
    const uint32_t r0 = (uint32_t)i * 64, nr = j->m->rows - r0 < 64 ? j->m->rows - r0 : 64;
    pk_k_gemm_f32(j->out + r0, j->os, j->m->f + (size_t)(r0 / 16) * j->m->cols * 16, j->m->cols, nr,
                  j->m->cols, j->x, j->xs, j->T, j->bias ? j->bias + r0 : NULL, 0, 0);
}

void co_product(pk_cohere *c, float *out, size_t os, const pk_mat *m, const float *bias,
                const pk_act *act, const float *x, size_t xs, uint32_t T) {
    if (m->f) {
        f32_job j = { out, os, xs, m, bias, x, T };
        pk_pool_run(c->pool, f32_item, &j, (int)((m->rows + 63) / 64));
        return;
    }
    pk_gemm_on(c->pool, &c->packed, out, os, &m->q, bias, act, 0, NULL, NULL);
    if (m->lo.q)                        /* the second plane, added to the first's */
        pk_gemm_on(c->pool, &c->packed, out, os, &m->lo, NULL, act, 1, NULL, NULL);
}

void co_product_add(pk_cohere *c, float *x, float *tmp, size_t os, const pk_mat *m, const float *bias,
                    const pk_act *act, const float *in, size_t xs, uint32_t T) {
    if (!m->f && !m->lo.q) {
        pk_gemm_on(c->pool, &c->packed, x, os, &m->q, bias, act, 1, NULL, NULL);
        return;
    }
    co_product(c, tmp, os, m, bias, act, in, xs, T);
    for (uint32_t t = 0; t < T; t++)
        co_add(x + (size_t)t * os, tmp + (size_t)t * os, m->rows);
}

void co_product_here(float *out, size_t os, const pk_mat *m, const float *bias, const float *x,
                     size_t xs, uint32_t T, int8_t *aq, float *ad) {
    if (m->f) {
        pk_k_gemm_f32(out, os, m->f, m->cols, m->rows, m->cols, x, xs, T, bias, 0, 0);
        return;
    }
    pk_act a = { aq, ad, m->cols, CO_QB, T };
    pk_k_quantize(&a, x, xs);
    pk_k_gemm_q8(out, os, m->q.q, m->q.s, bias, m->rows, &a, 0);
    if (m->lo.q)
        pk_k_gemm_q8(out, os, m->lo.q, m->lo.s, NULL, m->rows, &a, 1);
}

/* transformers' CohereAsrV2RMSNorm, T5's layer norm: no mean taken out and
 * no bias. n is a multiple of 16. */
void co_rms(float *out, const float *x, uint32_t n, const float *w, float eps) {
    pk_k_rmsnorm(out, n, x, n, 1, n, w, eps);
}

typedef struct { const float *x; float *out; uint32_t n; const float *w; float eps; } rms_job;

static void rms_item(void *arg, int i, int th) {
    (void)th;
    rms_job *j = arg;
    pk_k_rmsnorm(j->out + (size_t)i * j->n, j->n, j->x + (size_t)i * j->n, j->n, 1, j->n, j->w, j->eps);
}

typedef struct { rms_job r; const pk_act *act; } rmsq_job;

static void rmsq_item(void *arg, int i, int th) {
    (void)th;
    rmsq_job *j = arg;
    const uint32_t t0 = (uint32_t)i * 16, nt = j->act->T - t0 < 16 ? j->act->T - t0 : 16;
    pk_k_rmsnorm(j->r.out + (size_t)t0 * j->r.n, j->r.n, j->r.x + (size_t)t0 * j->r.n, j->r.n, nt,
                 j->r.n, j->r.w, j->r.eps);
    co_quantize_rows(j->act, j->r.out, j->r.n, t0, nt);
}

/* A norm's floats are quantized while they are in the cache of the core
 * that wrote them, and a module's norm and quantize are one pool run:
 * backend/avx2/CLIMB.md, 2026-12-07, C */
int co_rms_quantize(pk_cohere *c, pk_act *act, float *out, const float *x, uint32_t T, uint32_t n,
                    const float *w, float eps) {
    if (co_act(c, act, T, n))
        return -1;
    rmsq_job j = { { x, out, n, w, eps }, act };
    if (T <= 16)
        rmsq_item(&j, 0, 0);
    else
        pk_pool_run(c->pool, rmsq_item, &j, (int)((T + 15) / 16));
    return 0;
}

void co_rms_rows(pk_cohere *c, float *out, const float *x, uint32_t T, uint32_t n, const float *w,
                 float eps) {
    rms_job j = { x, out, n, w, eps };
    if (T == 1)
        co_rms(out, x, n, w, eps);
    else
        pk_pool_run(c->pool, rms_item, &j, (int)T);
}

/* transformers' apply_rotary_pos_emb: x cos + rotate_half(x) sin, with
 * rotate_half(x) = (-x2, x1) over x's two halves */
void co_rotate(float *x, const float *c, const float *s, uint32_t HD) {
    const uint32_t half = HD / 2;
    for (uint32_t i = 0; i < half; i++) {
        const float a = x[i], b = x[half + i];
        x[i] = a * c[i] - b * s[i];
        x[half + i] = b * c[i] + a * s[i];
    }
}

void co_add(float *dst, const float *src, size_t n) {
    for (size_t i = 0; i < n; i++)
        dst[i] = dst[i] + src[i];
}

/* -------------------------------------------------------- a transcriber --- */

int pk_model_cohere(const pk_model *m) { return m && m->co; }

void pk_cohere_describe(const pk_model *m, pk_cohere_info *out) {
    const pk_coherew *w = m ? m->co : NULL;
    if (!w) {                       /* another family's model: nothing to say */
        *out = (pk_cohere_info){ 0 };
        return;
    }
    *out = (pk_cohere_info){ w->dec_layers, w->H, w->QH, w->KH, w->P, w->max_tokens };
}

pk_cohere *pk_cohere_new(const pk_model *m, int threads) {
    if (!m || !m->co)
        return NULL;
    pk_cohere *c = calloc(1, sizeof *c);
    if (!c)
        return NULL;
    c->m = m;
    c->w = m->co;
    /* A thread a core of every kind but the slowest: a token's products
     * are small and each waits for its slowest thread, so an M4 Pro's four
     * E cores make a token three times as long (1.50 ms on twelve threads,
     * 0.51 on its eight P) and give the encoder nothing (0.219 s, 0.205):
     * backend/neon/CLIMB.md, 2026-12-08. */
    c->pool = pk_pool_new(threads > 0 ? threads : pk_os_cores_but_slowest());
    if (!c->pool) {
        free(c);
        return NULL;
    }
    c->nth = pk_pool_threads(c->pool);
    c->tws = calloc((size_t)c->nth, sizeof *c->tws);
    if (!c->tws) {
        pk_cohere_free(c);
        return NULL;
    }
    for (int i = 0; i < c->nth; i++)
        if (!(c->tws[i].mel = co_alloc(pk_mel_thread_scratch(m) * sizeof(float)))) {
            pk_cohere_free(c);
            return NULL;
        }
    return c;
}

void pk_cohere_free(pk_cohere *c) {
    if (!c)
        return;
    if (c->pool)
        pk_pool_free(c->pool);
    for (int i = 0; c->tws && i < c->nth; i++) {
        co_thread *t = &c->tws[i];
        free(t->mel), free(t->s1), free(t->s2), free(t->s3), free(t->s4), free(t->aq), free(t->ad), free(t->sc), free(t->gather);
    }
    free(c->tws);
#ifdef PK_ANE
    free(c->ane_x);
#endif
    free(c->y), free(c->feat), free(c->win), free(c->ebuf), free(c->aq), free(c->ad), free(c->dbuf);
    free(c->packed.x), free(c->packed.d), free(c->packed.st);
    free(c->kc), free(c->vc), free(c->xb), free(c->ck), free(c->cv), free(c->logits), free(c->ids);
    free(c->text);
    free(c->hc), free(c->hb), free(c->words), free(c->labels), free(c->ctc), free(c->em), free(c->alpha);
    free(c->bbuf), free(c->bp), free(c->span), free(c->score), free(c->dp), free(c->toks), free(c->wout), free(c->panel);
    for (int i = 0; c->slots && i < c->n_slots; i++)
        co_slot_free(&c->slots[i]);
    free(c->slots);
    free(c);
}

int pk_cohere_threads(const pk_cohere *c) { return c->nth; }

void pk_cohere_times_get(const pk_cohere *c, pk_cohere_times *out) { *out = c->times; }

#ifdef PK_ANE
void pk_cohere_set_ane(pk_cohere *c, struct pk_ane *e) { c->ane = e; }
#endif

void pk_cohere_defaults(pk_cohere_opts *o) {
    o->language = NULL;
    o->clean = 0;
    o->max_chunk_s = 30;
}

/* The id of the control piece spelled s, or -1 */
static long piece_id(const pk_model *m, const char *s) {
    const size_t n = strlen(s);
    for (uint32_t i = 0; i < m->n_pieces; i++)
        if (m->piece_type[i] == PK_PIECE_CONTROL && m->piece_off[i + 1] - m->piece_off[i] == n
            && !memcmp(m->piece_text + m->piece_off[i], s, n))
            return (long)i;
    return -1;
}

/* Whether the model was trained to be told `language`: one of the codes its
 * file lists (the metadata's "languages", the checkpoint's prompt slots)
 * with a token of its own.
 * The vocabulary has a token for many more, which the model never saw. */
int pk_cohere_language(const pk_model *m, const char *language) {
    const char *list = m && m->co ? pk_model_meta(m, "languages") : NULL;
    const size_t n = language ? strlen(language) : 0;
    if (!list || !n || strchr(language, ','))
        return 0;
    for (const char *p = list; *p;) {
        const char *e = strchr(p, ',');
        const size_t len = e ? (size_t)(e - p) : strlen(p);
        if (len == n && !memcmp(p, language, n)) {
            /* and its token is in the vocabulary, as the prompt needs it:
             * a file that lists a code it has no piece for cannot be told
             * it, and says so here instead of failing the run */
            char tok[24];
            return n <= 16 && snprintf(tok, sizeof tok, "<|%s|>", language) > 0 && piece_id(m, tok) >= 0;
        }
        p += len + (e != NULL);
    }
    return 0;
}

/* The decoder's prompt, as the checkpoint's chat template writes it:
 *
 *   "▁" <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|en|>
 *
 * the fifth <|clean|> for a transcript without fillers and repeats, the
 * sixth <|unklang|> for the model to tell the language itself. 6, or -1
 * for a language the model was not trained to be told. */
static long make_prompt(const pk_model *m, const pk_cohere_opts *o, uint32_t *p) {
    const pk_coherew *w = m->co;
    long lang = w->tok_unklang;
    if (o->language) {
        char tok[32];
        if (!pk_cohere_language(m, o->language) || strlen(o->language) > 16)
            return -1;
        snprintf(tok, sizeof tok, "<|%s|>", o->language);
        if ((lang = piece_id(m, tok)) < 0)
            return -1;
    }
    p[0] = w->tok_start;
    p[1] = w->tok_context;
    p[2] = w->tok_transcript;
    p[3] = w->tok_pnc;
    p[4] = o->clean ? w->tok_clean : w->tok_verbatim;
    p[5] = (uint32_t)lang;
    return 6;
}

#define CO_PROMPT 6

/* x through the features, the encoder and the cross-attention's keys and
 * values: the frames, or -1 */
static long hear(pk_cohere *c, const float *x, size_t n) {
    if (n > (size_t)CO_MAX_CHUNK_S * c->m->sample_rate)
        return -1;
    double t0 = pk_os_now();
    const long T = co_mel(c, x, n);
    if (T < 0)
        return -1;
    c->times.mel += pk_os_now() - t0;
    c->T = (uint32_t)T;
    if (getenv("PK_CO_FEAT")) { FILE *df = fopen(getenv("PK_CO_FEAT"), "wb"); fwrite(c->feat, sizeof(float), (size_t)T * c->m->n_mels, df); fclose(df); }
    t0 = pk_os_now();
    if (co_encode(c, (uint32_t)T))
        return -1;
    c->times.encoder += pk_os_now() - t0;
    t0 = pk_os_now();
    if (c->A && co_cross(c))
        return -1;
    c->times.cross += pk_os_now() - t0;
    return (long)c->A;
}

long pk_cohere_run(pk_cohere *c, const float *x, size_t n, const pk_cohere_opts *o, const uint32_t **ids) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    const long A = hear(c, x, n);
    if (A < 0)
        return -1;
    *ids = c->ids;
    if (!A)
        return 0;
    const long got = co_generate(c, prompt, CO_PROMPT, c->w->max_tokens - CO_PROMPT);
    *ids = c->ids;
    return got;
}

int pk_model_cohere_times(const pk_model *m) { return m->co && m->co->has_align; }

long pk_cohere_align(pk_cohere *c, const pk_cohere_opts *o, const uint32_t *ids, size_t n, const pk_ftok **toks,
                     const pk_cohere_word **words) {
    const double t0 = pk_os_now();
    if (co_align(c, o->language, ids, n, c->T)
        || co_grow((void **)&c->wout, &c->wout_cap, (c->n_words + 1) * sizeof *c->wout))
        return -1;
    for (size_t i = 0; i < c->n_words; i++)
        c->wout[i] = (pk_cohere_word){ c->words[i].first, c->words[i].count, c->words[i].start, c->words[i].end };
    c->times.align += pk_os_now() - t0;
    if (toks)
        *toks = c->toks;
    if (words)
        *words = c->wout;
    return (long)c->n_words;
}

long pk_cohere_score(pk_cohere *c, const float *x, size_t n, const pk_cohere_opts *o, const uint32_t *ids,
                     size_t nids, double *sum, size_t *flips) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    if (hear(c, x, n) <= 0)
        return -1;
    /* the tokens and the end token after them, which the model is to write too */
    uint32_t *all = malloc((nids + 1) * sizeof *all);
    if (!all)
        return -1;
    memcpy(all, ids, nids * sizeof *all);
    all[nids] = c->w->tok_eos;
    const long got = co_score(c, prompt, CO_PROMPT, all, nids + 1, sum, flips);
    free(all);
    return got;
}

/* ----------------------------------------------------------------- text --- */

static const char SPACE[3] = { (char)0xE2, (char)0x96, (char)0x81 };   /* U+2581 */
static const char BAD[3] = { (char)0xEF, (char)0xBF, (char)0xBD };     /* U+FFFD */

/* The text as it is written: the white space at its start is left out as
 * it comes, and the run of it at the end is counted, to be taken off */
typedef struct { char *out; size_t cap, len, trail; } writer;

static void put(writer *w, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const int space = s[i] == ' ' || (s[i] >= '\t' && s[i] <= '\r');
        if (space && !w->len)
            continue;
        if (w->len < w->cap)
            w->out[w->len] = s[i];
        w->len++;
        w->trail = space ? w->trail + 1 : 0;
    }
}

/* The bytes a character of n bytes starting with c has, 0 if c starts none */
static size_t utf8_want(unsigned char c) {
    return c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
}

/* A run of byte pieces as tokenizers' ByteFallback decoder writes it: the
 * text they spell if they are UTF-8 (Rust's from_utf8: no overlong form,
 * no surrogate, nothing past U+10FFFF), else U+FFFD for each byte. A NUL,
 * which is UTF-8 and would end the text for a C caller, writes nothing. */
static void put_bytes(writer *w, const unsigned char *b, size_t n) {
    int ok = 1;
    for (size_t i = 0; i < n && ok;) {
        const size_t k = utf8_want(b[i]);
        ok = k && i + k <= n;
        uint32_t cp = k == 1 ? b[i] : k == 2 ? b[i] & 0x1Fu : k == 3 ? b[i] & 0x0Fu : b[i] & 0x07u;
        for (size_t j = 1; ok && j < k; j++) {
            ok = (b[i + j] & 0xC0) == 0x80;
            cp = cp << 6 | (b[i + j] & 0x3Fu);
        }
        ok = ok && cp >= (k == 1 ? 0u : k == 2 ? 0x80u : k == 3 ? 0x800u : 0x10000u) && cp <= 0x10FFFF
          && !(cp >= 0xD800 && cp <= 0xDFFF);
        i += k;
    }
    for (size_t i = 0; i < n; i++)
        if (!ok)
            put(w, BAD, 3);
        else if (b[i])
            put(w, (const char *)b + i, 1);
}


/* The checkpoint's tokenizer's decoder (tokenizer.json: Replace, ByteFallback,
 * Fuse, Strip), with skip_special_tokens, and the processor's strip() after
 * it: a control piece and the unknown piece write nothing, a byte piece its
 * byte, any other its text with U+2581 a space; and the white space at
 * both ends is left out. Returns the text's length whatever cap is; out
 * holds what fits of it, whole characters, and a NUL. */
size_t co_text(const pk_model *m, const void *ids, size_t stride, size_t n, char *out, size_t cap) {
#define ID(i) (*(const uint32_t *)(const void *)((const char *)ids + (i) * stride))
    writer w = { out, cap ? cap - 1 : 0, 0, 0 };
    unsigned char run[64];
    size_t nrun = 0;
    for (size_t i = 0; i <= n; i++) {
        const int type = i < n && ID(i) < m->n_pieces ? m->piece_type[ID(i)] : PK_PIECE_CONTROL;
        const char *s = i < n && ID(i) < m->n_pieces ? m->piece_text + m->piece_off[ID(i)] : NULL;
        if (type == PK_PIECE_BYTE) {
            if (nrun == sizeof run) {
                /* a full run is written up to its last character's start,
                 * which may have bytes still to come */
                size_t j = nrun - 1;
                while (j && (run[j] & 0xC0) == 0x80 && nrun - j < 4)
                    j--;
                if (!j || j + utf8_want(run[j]) <= nrun)
                    j = nrun;
                put_bytes(&w, run, j);
                memmove(run, run + j, nrun - j);
                nrun -= j;
            }
            run[nrun++] = (unsigned char)s[0];
            continue;
        }
        if (nrun)
            put_bytes(&w, run, nrun);
        nrun = 0;
        if (type != PK_PIECE_NORMAL && type != PK_PIECE_USER)
            continue;
        const size_t len = m->piece_off[ID(i) + 1] - m->piece_off[ID(i)];
        for (size_t k = 0; k < len;) {
            if (len - k >= 3 && !memcmp(s + k, SPACE, 3)) {
                put(&w, " ", 1);
                k += 3;
            } else
                put(&w, s + k++, 1);
        }
    }
    w.len -= w.trail;
    if (cap) {
        /* what fits, and of a character cut by the end of out, none */
        size_t end = w.len < w.cap ? w.len : w.cap, j = end;
        while (j && ((unsigned char)out[j - 1] & 0xC0) == 0x80)
            j--;
        if (end < w.len && j && j - 1 + utf8_want((unsigned char)out[j - 1]) > end)
            end = j - 1;
        out[end] = 0;
    }
    return w.len;
#undef ID
}

size_t pk_cohere_text(const pk_model *m, const uint32_t *ids, size_t n, char *out, size_t cap) {
    return co_text(m, ids, sizeof *ids, n, out, cap);
}

/* ---------------------------------------------------------- a recording --- */

/* Samples the VAD takes in one call: 16 s */
#define CO_VAD_RUN (512 * PK_VAD_SAMPLES)

/* Run pk_cohere_align on a saved co_slot without copying feat/hc/hb. */
static long co_align_slot(pk_cohere *c, const co_slot *s, const pk_cohere_opts *o,
                          const pk_ftok **toks, const pk_cohere_word **words) {
    float *save_feat = c->feat, *save_hc = c->hc, *save_hb = c->hb;
    const uint32_t save_T = c->T, save_A = c->A;
    c->feat = s->feat;
    c->hc = s->hc;
    c->hb = s->hb;
    c->T = s->T0;
    c->A = s->A;
    const long nw = pk_cohere_align(c, o, s->ids, s->n_ids, toks, words);
    c->feat = save_feat;
    c->hc = save_hc;
    c->hb = save_hb;
    c->T = save_T;
    c->A = save_A;
    return nw;
}

static int co_slot_save_feat(co_slot *ds, const float *feat, uint32_t T0, uint32_t M) {
    ds->T0 = T0;
    if (!T0)
        return 0;
    const size_t fbytes = (size_t)T0 * M * sizeof(float);
    if (co_grow((void **)&ds->feat, &ds->feat_cap, fbytes))
        return -1;
    memcpy(ds->feat, feat, fbytes);
    return 0;
}

static int co_slot_save_taps(co_slot *ds, const float *hc, const float *hb, uint32_t A, uint32_t D) {
    if (!A)
        return 0;
    const size_t xbytes = (size_t)A * D * sizeof(float);
    if (xbytes > ds->tap_cap) {
        free(ds->hc), free(ds->hb);
        ds->hc = co_alloc(xbytes);
        ds->hb = co_alloc(xbytes);
        ds->tap_cap = ds->hc && ds->hb ? xbytes : 0;
        if (!ds->tap_cap)
            return -1;
    }
    memcpy(ds->hc, hc, xbytes);
    memcpy(ds->hb, hb, xbytes);
    return 0;
}

static co_slot *co_ensure_slots(pk_cohere *c, int B) {
    if (B > c->n_slots) {
        co_slot *s = realloc(c->slots, (size_t)B * sizeof *s);
        if (!s)
            return NULL;
        memset(s + c->n_slots, 0, (size_t)(B - c->n_slots) * sizeof *s);
        c->slots = s;
        c->n_slots = B;
    }
    for (int k = 0; k < B; k++) {
        c->slots[k].active = 0;
        c->slots[k].state = 0;
        c->slots[k].n_ids = 0;
        c->slots[k].A = 0;
        c->slots[k].T0 = 0;
    }
    return c->slots;
}

static int co_batch_size(const pk_cohere *c, size_t n) {
    const int def = c->w->dec_layers <= 4 ? 16 : 8;
    int b = pk_env_int("PKTITO_COHERE_BATCH", def);
    if (b < 1)
        b = 1;
    if (b > CO_BATCH_MAX)
        b = CO_BATCH_MAX;
    if ((size_t)b > n)
        b = (int)n;
    return b;
}

#ifdef PK_ANE
/* One chunk's asynchronous Neural Engine encode in co_run_chunks_ane. */
typedef struct {
    pk_cohere *c;
    int slot, cpu, failed;
    uint32_t T0, Te;
    float *feat, *x, *hc, *hb;
    size_t feat_cap, x_cap;
    pk_seg seg;
    dispatch_semaphore_t done;
} co_ane_slot;

static void co_ane_run_fn(void *arg) {
    co_ane_slot *s = arg;
    const int has_align = s->c->w->has_align;
    s->Te = pk_ane_encode_taps(s->c->ane, s->slot, s->feat, s->T0, s->x,
                               has_align ? s->hc : NULL, has_align ? s->hb : NULL);
    if (!s->Te)
        s->failed = 1;
    dispatch_semaphore_signal(s->done);
}

static int co_ane_send(pk_cohere *c, const pk_audio *x, pk_seg seg, float *pcm, size_t pcm_cap,
                       co_ane_slot *s) {
    const pk_model *m = c->m;
    const size_t cn = (size_t)(seg.end - seg.start);
    s->seg = seg;
    s->cpu = 0;
    s->failed = 0;
    s->T0 = 0;
    s->Te = 0;
    if (cn > (size_t)CO_MAX_CHUNK_S * m->sample_rate || cn > pcm_cap || pk_audio_read(x, seg.start, pcm, cn)) {
        s->failed = 1;
        dispatch_semaphore_signal(s->done);
        return -1;
    }
    const double t0 = pk_os_now();
    const long T = co_mel(c, pcm, cn);
    c->times.mel += pk_os_now() - t0;
    if (T < 0) {
        s->failed = 1;
        dispatch_semaphore_signal(s->done);
        return -1;
    }
    s->T0 = (uint32_t)T;
    if (T == 0) {
        dispatch_semaphore_signal(s->done);
        return 0;
    }
    const uint32_t T3 = pk_enc_frames((uint32_t)T);
    const size_t fbytes = (size_t)T * m->n_mels * sizeof(float);
    const size_t xbytes = (size_t)T3 * m->d_model * sizeof(float);
    if (co_grow((void **)&s->feat, &s->feat_cap, fbytes)) {
        s->failed = 1;
        dispatch_semaphore_signal(s->done);
        return -1;
    }
    memcpy(s->feat, c->feat, fbytes);
    if ((uint32_t)T > pk_ane_frames(c->ane)) {
        s->cpu = 1;
        dispatch_semaphore_signal(s->done);
        return 0;
    }
    if (xbytes > s->x_cap) {
        free(s->x), free(s->hc), free(s->hb);
        s->x = co_alloc(xbytes);
        s->hc = c->w->has_align ? co_alloc(xbytes) : NULL;
        s->hb = c->w->has_align ? co_alloc(xbytes) : NULL;
        s->x_cap = s->x && (!c->w->has_align || (s->hc && s->hb)) ? xbytes : 0;
        if (!s->x_cap) {
            s->failed = 1;
            dispatch_semaphore_signal(s->done);
            return -1;
        }
    }
    dispatch_async_f(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), s, co_ane_run_fn);
    return 0;
}

/* Continuous batching over ANE: up to depth Neural Engine predictions stay in
 * flight while up to B ready chunks decode together in lockstep on the CPU
 * pool. Chunks join the active batch as soon as ANE finishes them and retire
 * (align + emit in order) as soon as they hit EOS. */
static int co_run_chunks_ane(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                             const pk_cohere_opts *o, int depth, int B, co_chunk_done_fn fn, void *arg) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    /* depth in-flight ANE slots plus 1 spare slot so we dispatch the next ANE
     * prediction BEFORE running co_slot_cross/prefill on the chunk just taken. */
    if (depth > PK_ANE_SLOTS - 2)
        depth = PK_ANE_SLOTS - 2;
    const int n_ane = depth + 1;
    size_t longest = 1;
    for (size_t i = 0; i < n; i++) {
        const size_t cn = (size_t)(segs[i].end - segs[i].start);
        if (cn > longest)
            longest = cn;
    }
    float *pcm = malloc(longest * sizeof *pcm);
    if (!pcm)
        return -1;
    co_slot *dec_slots = co_ensure_slots(c, B);
    if (!dec_slots) {
        free(pcm);
        return -1;
    }
    co_ane_slot ane_slots[PK_ANE_SLOTS - 1];
    memset(ane_slots, 0, sizeof ane_slots);
    for (int k = 0; k < n_ane; k++) {
        ane_slots[k].c = c;
        ane_slots[k].slot = k;
        ane_slots[k].done = dispatch_semaphore_create(0);
    }

    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    size_t ane_sent = 0, ane_taken = 0, next_emit = 0;
    int n_used = 0, rc = 0;

    while (next_emit < n && !rc) {
        /* 1. Keep ANE pipeline filled up to depth. */
        while (ane_sent < n && (ane_sent - ane_taken) < (size_t)depth) {
            if (co_ane_send(c, x, segs[ane_sent], pcm, longest, &ane_slots[ane_sent % (size_t)n_ane]))
                rc = -1;
            ane_sent++;
            if (rc)
                break;
        }
        if (rc)
            break;

        /* 2. Admit finished ANE chunks into free decoder slots (blocking when
         *    nothing is decoding, or on multi-chunk runs until at least 2
         *    chunks are ready so the decoder batches instead of chasing ANE
         *    at T=1). */
        const int min_batch = (B >= 2 && n >= 4) ? 2 : 1;
        while (ane_taken < ane_sent && n_used < B) {
            int nact = 0;
            for (int k = 0; k < B; k++)
                nact += dec_slots[k].state == 1;
            co_ane_slot *as = &ane_slots[ane_taken % (size_t)n_ane];
            if (nact == 0 || (nact < min_batch && ane_taken < n)) {
                const double t0 = pk_os_now();
                dispatch_semaphore_wait(as->done, DISPATCH_TIME_FOREVER);
                c->times.encoder += pk_os_now() - t0;
            } else {
                if (dispatch_semaphore_wait(as->done, DISPATCH_TIME_NOW) != 0)
                    break;
            }
            const size_t chunk_i = ane_taken++;
            if (as->failed) {
                rc = -1;
                break;
            }
            /* Immediately fire the next ANE prediction into the spare slot so
             * the Neural Engine never waits on CPU cross-projection/prefill. */
            if (ane_sent < n && (ane_sent - ane_taken) < (size_t)depth) {
                if (co_ane_send(c, x, segs[ane_sent], pcm, longest, &ane_slots[ane_sent % (size_t)n_ane]))
                    rc = -1;
                ane_sent++;
                if (rc)
                    break;
            }
            int di = -1;
            for (int k = 0; k < B; k++)
                if (dec_slots[k].state == 0) {
                    di = k;
                    break;
                }
            co_slot *ds = &dec_slots[di];
            ds->chunk_idx = chunk_i;
            ds->seg = as->seg;
            ds->A = 0;
            ds->n_ids = 0;
            ds->active = 0;
            if (co_slot_save_feat(ds, as->feat, as->T0, m->n_mels)) {
                rc = -1;
                break;
            }
            if (as->T0 > 0) {
                const float *enc_x = as->x;
                uint32_t enc_A = as->Te;
                const float *enc_hc = as->hc, *enc_hb = as->hb;
                if (as->cpu) {
                    const size_t fbytes = (size_t)as->T0 * m->n_mels * sizeof(float);
                    if (co_grow((void **)&c->feat, &c->feat_cap, fbytes)) {
                        rc = -1;
                        break;
                    }
                    memcpy(c->feat, as->feat, fbytes);
                    const double t0 = pk_os_now();
                    if (co_encode(c, as->T0)) {
                        rc = -1;
                        break;
                    }
                    c->times.encoder += pk_os_now() - t0;
                    enc_x = c->x;
                    enc_A = c->A;
                    enc_hc = c->hc;
                    enc_hb = c->hb;
                }
                if (enc_A > 0) {
                    if (w->has_align && co_slot_save_taps(ds, enc_hc, enc_hb, enc_A, m->d_model)) {
                        rc = -1;
                        break;
                    }
                    const double t0 = pk_os_now();
                    if (co_slot_cross(c, ds, enc_x, enc_A)) {
                        rc = -1;
                        break;
                    }
                    c->times.cross += pk_os_now() - t0;
                    if (co_slot_prefill(c, ds, prompt, CO_PROMPT)) {
                        rc = -1;
                        break;
                    }
                    ds->state = 1;
                } else {
                    ds->state = 2;
                }
            } else {
                ds->state = 2;
            }
            n_used++;
        }
        if (rc)
            break;

        /* 3. Step all active decoder slots together in one batched pass. */
        co_slot *act[CO_BATCH_MAX];
        uint32_t nact = 0;
        for (int k = 0; k < B; k++)
            if (dec_slots[k].state == 1)
                act[nact++] = &dec_slots[k];
        if (nact > 0) {
            if (co_slots_step(c, act, nact, w->max_tokens - CO_PROMPT)) {
                rc = -1;
                break;
            }
            for (uint32_t k = 0; k < nact; k++)
                if (!act[k]->active)
                    act[k]->state = 2;
        }

        /* 4. Align and deliver consecutive completed chunks in order. */
        while (next_emit < n && !rc) {
            int found = -1;
            for (int k = 0; k < B; k++)
                if (dec_slots[k].state == 2 && dec_slots[k].chunk_idx == next_emit) {
                    found = k;
                    break;
                }
            if (found < 0)
                break;
            co_slot *ds = &dec_slots[found];
            const pk_ftok *toks;
            const pk_cohere_word *words;
            const long nw = co_align_slot(c, ds, o, &toks, &words);
            if (nw < 0) {
                rc = -1;
                break;
            }
            rc = fn(arg, next_emit, ds->seg, ds->ids, (long)ds->n_ids, toks, words, nw);
            ds->state = 0;
            n_used--;
            next_emit++;
        }
    }

    for (size_t j = ane_taken; j < ane_sent; j++)
        dispatch_semaphore_wait(ane_slots[j % (size_t)n_ane].done, DISPATCH_TIME_FOREVER);
    for (int k = 0; k < n_ane; k++) {
        free(ane_slots[k].feat), free(ane_slots[k].x), free(ane_slots[k].hc), free(ane_slots[k].hb);
        dispatch_release(ane_slots[k].done);
    }
    free(pcm);
    return rc;
}
#endif

static int co_run_chunks_batch(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                               const pk_cohere_opts *o, int B, co_chunk_done_fn fn, void *arg) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    size_t longest = 1;
    for (size_t i = 0; i < n; i++) {
        const size_t cn = (size_t)(segs[i].end - segs[i].start);
        if (cn > longest)
            longest = cn;
    }
    float *pcm = malloc(longest * sizeof *pcm);
    if (!pcm)
        return -1;
    co_slot *slots = co_ensure_slots(c, B);
    if (!slots) {
        free(pcm);
        return -1;
    }
    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    int rc = 0;

    for (size_t base = 0; base < n && !rc; base += (size_t)B) {
        const size_t nb = n - base < (size_t)B ? n - base : (size_t)B;
        /* 1. Encode, cross-project, and prefill each chunk in this wave. */
        for (size_t k = 0; k < nb && !rc; k++) {
            co_slot *s = &slots[k];
            const pk_seg seg = segs[base + k];
            const size_t cn = (size_t)(seg.end - seg.start);
            s->chunk_idx = base + k;
            s->seg = seg;
            s->A = 0;
            s->n_ids = 0;
            s->active = 0;
            if (cn > (size_t)CO_MAX_CHUNK_S * m->sample_rate || pk_audio_read(x, seg.start, pcm, cn)) {
                rc = -1;
                break;
            }
            double t0 = pk_os_now();
            const long T = co_mel(c, pcm, cn);
            c->times.mel += pk_os_now() - t0;
            if (T < 0 || co_slot_save_feat(s, c->feat, (uint32_t)T, m->n_mels)) {
                rc = -1;
                break;
            }
            c->T = (uint32_t)T;
            if (T == 0)
                continue;
            t0 = pk_os_now();
            if (co_encode(c, (uint32_t)T)) {
                rc = -1;
                break;
            }
            c->times.encoder += pk_os_now() - t0;
            if (!c->A)
                continue;
            if (w->has_align && co_slot_save_taps(s, c->hc, c->hb, c->A, m->d_model)) {
                rc = -1;
                break;
            }
            t0 = pk_os_now();
            if (co_slot_cross(c, s, c->x, c->A)) {
                rc = -1;
                break;
            }
            c->times.cross += pk_os_now() - t0;
            if (co_slot_prefill(c, s, prompt, CO_PROMPT)) {
                rc = -1;
                break;
            }
        }
        /* 2. Decode all chunks in this wave together until every one finishes. */
        while (!rc) {
            co_slot *act[CO_BATCH_MAX];
            uint32_t nact = 0;
            for (size_t k = 0; k < nb; k++)
                if (slots[k].active)
                    act[nact++] = &slots[k];
            if (!nact)
                break;
            if (co_slots_step(c, act, nact, w->max_tokens - CO_PROMPT))
                rc = -1;
        }
        /* 3. Align and emit each chunk in order. */
        for (size_t k = 0; k < nb && !rc; k++) {
            const pk_ftok *toks;
            const pk_cohere_word *words;
            const long nw = co_align_slot(c, &slots[k], o, &toks, &words);
            if (nw < 0) {
                rc = -1;
                break;
            }
            rc = fn(arg, base + k, slots[k].seg, slots[k].ids, (long)slots[k].n_ids, toks, words, nw);
        }
    }

    free(pcm);
    return rc;
}

int co_run_chunks(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                  const pk_cohere_opts *o, co_chunk_done_fn fn, void *arg) {
    if (n == 0)
        return 0;
    const int B = co_batch_size(c, n);
#ifdef PK_ANE
    const int depth = pk_env_int("PKTITO_ANE_INFLIGHT", pk_os_cores() >= 20 ? 2 : 1);
    if (c->ane && n > 1 && depth >= 1)
        return co_run_chunks_ane(c, x, segs, n, o, depth, B, fn, arg);
#endif
    if (n > 1 && B > 1)
        return co_run_chunks_batch(c, x, segs, n, o, B, fn, arg);
    size_t longest = 1;
    for (size_t i = 0; i < n; i++) {
        const size_t cn = (size_t)(segs[i].end - segs[i].start);
        if (cn > longest)
            longest = cn;
    }
    float *cx = malloc(longest * sizeof *cx);
    if (!cx)
        return -1;
    int rc = 0;
    for (size_t i = 0; i < n && !rc; i++) {
        const size_t cn = (size_t)(segs[i].end - segs[i].start);
        const uint32_t *ids;
        if (pk_audio_read(x, segs[i].start, cx, cn)) {
            rc = -1;
            break;
        }
        const long got = pk_cohere_run(c, cx, cn, o, &ids);
        if (got < 0) {
            rc = (int)got;
            break;
        }
        const pk_ftok *toks;
        const pk_cohere_word *words;
        const long nw = pk_cohere_align(c, o, ids, (size_t)got, &toks, &words);
        if (nw < 0) {
            rc = -1;
            break;
        }
        rc = fn(arg, i, segs[i], ids, got, toks, words, nw);
    }
    free(cx);
    return rc;
}

typedef struct {
    pk_cohere *c;
    size_t nc;
    pk_cohere_fn fn;
    void *arg;
} co_trans_ctx;

static int co_trans_cb(void *arg, size_t i, pk_seg seg, const uint32_t *ids, long n_ids,
                       const pk_ftok *toks, const pk_cohere_word *words, long n_words) {
    co_trans_ctx *t = arg;
    const size_t need = pk_cohere_text(t->c->m, ids, (size_t)n_ids, NULL, 0) + 1;
    if (co_grow((void **)&t->c->text, &t->c->text_cap, need))
        return -1;
    pk_cohere_text(t->c->m, ids, (size_t)n_ids, t->c->text, need);
    pk_cohere_chunk out = { i, t->nc, seg, ids, (size_t)n_ids, t->c->text, toks, words, (size_t)n_words };
    return t->fn(t->arg, &out);
}

/* A recording as Parakeet's is cut (pk_asr_transcribe): Silero's speech,
 * pk_chunks' chunks of at most max_chunk_s, each read into one buffer and
 * run alone (or pipelined when using ANE). */
int pk_cohere_transcribe(pk_cohere *c, const pk_audio *x, const pk_cohere_opts *o, pk_cohere_fn fn,
                         void *arg) {
    const pk_model *m = c->m;
    const int rate = (int)m->sample_rate;
    if (x->n < 0 || !(o->max_chunk_s >= 1 && o->max_chunk_s <= CO_MAX_CHUNK_S))
        return -1;
    const size_t n = (size_t)x->n;
    const int64_t max_len = (int64_t)(o->max_chunk_s * rate);
    const size_t frames = (n + PK_VAD_SAMPLES - 1) / PK_VAD_SAMPLES;
    float *probs = malloc((frames + 1) * sizeof *probs);
    float *buf = malloc(CO_VAD_RUN * sizeof *buf);
    pk_seg *sp = malloc((2 * frames + 1) * sizeof *sp), *ch = NULL;
    pk_vad *v = pk_vad_new(m);
    int rc = -1;
    if (!probs || !buf || !sp || !v)
        goto done;
    for (size_t at = 0; at < n; at += CO_VAD_RUN) {
        const size_t got = n - at < CO_VAD_RUN ? n - at : CO_VAD_RUN;
        const size_t nf = (got + PK_VAD_SAMPLES - 1) / PK_VAD_SAMPLES;
        memset(buf, 0, CO_VAD_RUN * sizeof *buf);           /* the last frame's silence */
        if (pk_audio_read(x, (int64_t)at, buf, got))
            goto done;
        pk_vad_probs(v, buf, nf, probs + at / PK_VAD_SAMPLES);
    }
    pk_seg_params p;
    pk_seg_defaults(&p);
    p.max_speech_s = o->max_chunk_s - 2 * p.speech_pad_ms / 1000 - 0.1;
    const size_t ns = pk_segments(probs, frames, rate, (int64_t)n, &p, sp, 2 * frames + 1);
    if (!(ch = malloc((2 * ns + 2 + n / (size_t)max_len + 1) * sizeof *ch)))
        goto done;
    const long nc = pk_chunks(x, sp, ns, max_len, ch);
    if (nc < 0)
        goto done;
    co_trans_ctx ctx = { c, (size_t)nc, fn, arg };
    rc = co_run_chunks(c, x, ch, (size_t)nc, o, co_trans_cb, &ctx);
done:
    if (v)
        pk_vad_free(v);
    free(probs);
    free(buf);
    free(sp);
    free(ch);
    return rc;
}
