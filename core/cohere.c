/* Cohere Transcribe 2 on pktito's engine: a chunk of audio to its tokens,
 * the tokens to text, and a recording as Silero's chunks. The encoder is
 * core/cohere_encoder.c, the decoder core/cohere_decoder.c; docs/COHERE.md
 * says what was measured against transformers' run of the checkpoint.
 */
#include "cohere.h"
#include "asr.h"
#include "kernels.h"
#include "mel.h"
#include "os.h"
#include "passes.h"
#include "pkf.h"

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

int co_quantize(pk_cohere *c, pk_act *act, const float *x, size_t xs, uint32_t T, uint32_t n) {
    if (co_grow((void **)&c->aq, &c->aq_cap, (size_t)T * n)
        || co_grow((void **)&c->ad, &c->ad_cap, (size_t)T * (n / CO_QB) * sizeof(float)))
        return -1;
    act->q = c->aq;
    act->d = c->ad;
    pk_quantize_on(c->pool, act, x, xs, T, n, CO_QB);
    return 0;
}

int co_act(pk_cohere *c, pk_act *act, uint32_t T, uint32_t n) {
    if (co_grow((void **)&c->aq, &c->aq_cap, (size_t)T * n)
        || co_grow((void **)&c->ad, &c->ad_cap, (size_t)T * (n / CO_QB) * sizeof(float)))
        return -1;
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
    pk_gemm_on(c->pool, NULL, out, os, &m->q, bias, act, 0, NULL, NULL);
    if (m->lo.q)                        /* the second plane, added to the first's */
        pk_gemm_on(c->pool, NULL, out, os, &m->lo, NULL, act, 1, NULL, NULL);
}

void co_product_add(pk_cohere *c, float *x, float *tmp, size_t os, const pk_mat *m, const float *bias,
                    const pk_act *act, const float *in, size_t xs, uint32_t T) {
    if (!m->f && !m->lo.q) {
        pk_gemm_on(c->pool, NULL, x, os, &m->q, bias, act, 1, NULL, NULL);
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
    float acc[PK_LANES] = { 0 };
    for (uint32_t i = 0; i < n; i += PK_LANES)
        for (uint32_t l = 0; l < PK_LANES; l++)
            acc[l] = acc[l] + x[i + l] * x[i + l];
    for (int h = PK_LANES / 2; h >= 1; h /= 2)
        for (int l = 0; l < h; l++)
            acc[l] = acc[l] + acc[l + h];
    const float r = 1.0f / sqrtf(acc[0] / (float)n + eps);
    for (uint32_t i = 0; i < n; i++)
        out[i] = x[i] * r * w[i];
}

typedef struct { const float *x; float *out; uint32_t n; const float *w; float eps; } rms_job;

static void rms_item(void *arg, int i, int th) {
    (void)th;
    rms_job *j = arg;
    co_rms(j->out + (size_t)i * j->n, j->x + (size_t)i * j->n, j->n, j->w, j->eps);
}

typedef struct { rms_job r; const pk_act *act; } rmsq_job;

static void rmsq_item(void *arg, int i, int th) {
    rmsq_job *j = arg;
    const uint32_t t0 = (uint32_t)i * 16, nt = j->act->T - t0 < 16 ? j->act->T - t0 : 16;
    for (uint32_t t = t0; t < t0 + nt; t++)
        rms_item(&j->r, (int)t, th);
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
    free(c->y), free(c->feat), free(c->win), free(c->ebuf), free(c->aq), free(c->ad), free(c->dbuf);
    free(c->kc), free(c->vc), free(c->xb), free(c->ck), free(c->cv), free(c->logits), free(c->ids);
    free(c->text);
    free(c->hc), free(c->hb), free(c->words), free(c->labels), free(c->ctc), free(c->em), free(c->alpha);
    free(c->bbuf), free(c->bp), free(c->span), free(c->score), free(c->dp), free(c->toks), free(c->wout), free(c->panel);
    free(c);
}

int pk_cohere_threads(const pk_cohere *c) { return c->nth; }

void pk_cohere_times_get(const pk_cohere *c, pk_cohere_times *out) { *out = c->times; }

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

/* A recording as Parakeet's is cut (pk_asr_transcribe): Silero's speech,
 * pk_chunks' chunks of at most max_chunk_s, each read into one buffer and
 * run alone. The checkpoint's own processor cuts at the quietest tenth of a
 * second in the last 5 s of each 35 s instead; the two are not yet compared
 * (docs/COHERE.md). What is held of the recording is the longest chunk, and the VAD's
 * probability a frame. */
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
    float *cx = NULL;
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
    size_t longest = 1;
    for (long i = 0; i < nc; i++)
        if ((size_t)(ch[i].end - ch[i].start) > longest)
            longest = (size_t)(ch[i].end - ch[i].start);
    if (!(cx = malloc(longest * sizeof *cx)))
        goto done;
    rc = 0;
    for (long i = 0; i < nc && !rc; i++) {
        const size_t cn = (size_t)(ch[i].end - ch[i].start);
        const uint32_t *ids;
        if (pk_audio_read(x, ch[i].start, cx, cn)) {
            rc = -1;
            break;
        }
        const long got = pk_cohere_run(c, cx, cn, o, &ids);
        if (got < 0) {
            rc = (int)got;
            break;
        }
        const size_t need = pk_cohere_text(m, ids, (size_t)got, NULL, 0) + 1;
        if (co_grow((void **)&c->text, &c->text_cap, need)) {
            rc = -1;
            break;
        }
        pk_cohere_text(m, ids, (size_t)got, c->text, need);
        const pk_ftok *toks;
        const pk_cohere_word *words;
        const long nw = pk_cohere_align(c, o, ids, (size_t)got, &toks, &words);
        if (nw < 0) {
            rc = -1;
            break;
        }
        pk_cohere_chunk out = { (size_t)i, (size_t)nc, ch[i], ids, (size_t)got, c->text, toks, words, (size_t)nw };
        rc = fn(arg, &out);
    }
done:
    if (v)
        pk_vad_free(v);
    free(probs);
    free(buf);
    free(sp);
    free(ch);
    free(cx);
    return rc;
}
