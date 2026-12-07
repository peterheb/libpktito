/* A Cohere Transcribe 2 file against another run of the model, a recording
 * at a time: what tools/cohere_quantcheck.py reads (docs/COHERE.md).
 *
 *   cocheck MODEL.pkf < manifest > results
 *
 * A manifest line is a 16 kHz mono WAV of 35 s at most, a language's code
 * ("-" for the model to tell it) and the reference's tokens for it,
 * tab-separated, the tokens with spaces between them. A result line is the
 * WAV, the tokens this file writes for it, their text, and for the reference's tokens
 * and the end token after them the log probability this file gives them
 * and how many of them it would not have written, how many there are, the
 * seconds the transcription took, and the reference's tokens' words, each
 * first:count:start:end, tokens and 10 ms frames.
 *
 *   cocheck MODEL.pkf --labels < lines > words
 *
 * The text side of word times alone, with no audio: a line is a language's
 * code and a transcript's tokens, and its result each word the tokens make,
 * first:count:labels, the alignment head's labels with commas between
 * them (core/cohere_align.c, co_words).
 */
#include "cohere.h"
#include "pktito.h"
#include "wav.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

double pk_os_now(void);

int main(int argc, char **argv) {
    char err[256];
    if (argc < 2) {
        fprintf(stderr, "usage: cocheck MODEL.pkf [THREADS] < manifest\n");
        return 2;
    }
    pk_model *m = pk_model_load(argv[1], err, sizeof err);
    if (!m || !pk_model_cohere(m)) {
        fprintf(stderr, "cocheck: %s: %s\n", argv[1], m ? "not a Cohere model" : err);
        return 1;
    }
    const int labels = argc > 2 && !strcmp(argv[2], "--labels");
    pk_cohere *c = pk_cohere_new(m, argc > 2 && !labels ? atoi(argv[2]) : 0);
    static char line[1 << 16];
    static float x[35 * 16000 + 1];
    static uint32_t ref[4096];
    while (labels && fgets(line, sizeof line, stdin)) {
        char *lang = strtok(line, "\t\n"), *ids = strtok(NULL, "\t\n");
        size_t nref = 0;
        for (char *t = ids ? strtok(ids, " ") : NULL; t && nref < 4096; t = strtok(NULL, " "))
            ref[nref++] = (uint32_t)strtoul(t, NULL, 10);
        if (!lang || co_words(c, strcmp(lang, "-") ? lang : NULL, ref, nref)) {
            fprintf(stderr, "cocheck: a line without a language, or out of memory\n");
            return 1;
        }
        for (size_t i = 0; i < c->n_words; i++) {
            const co_word *w = &c->words[i];
            printf("%s%u:%u:", i ? " " : "", (unsigned)w->first, (unsigned)w->count);
            for (uint32_t k = 0; k < w->nlab; k++)
                printf("%s%d", k ? "," : "", (int)c->labels[w->lab0 + k]);
        }
        printf("\n");
    }
    while (fgets(line, sizeof line, stdin)) {
        char *wav = strtok(line, "\t\n"), *lang = strtok(NULL, "\t\n"), *ids = strtok(NULL, "\t\n");
        if (!wav || !lang)
            continue;
        size_t nref = 0;
        for (char *t = ids ? strtok(ids, " ") : NULL; t && nref < 4096; t = strtok(NULL, " "))
            ref[nref++] = (uint32_t)strtoul(t, NULL, 10);
        pk_wav_info info;
        pk_wav *w = pk_wav_open(wav, &info, err, sizeof err);
        if (!w || info.rate != 16000 || info.channels != 1) {
            fprintf(stderr, "cocheck: %s: %s\n", wav, w ? "not 16 kHz mono" : err);
            return 1;
        }
        const size_t n = pk_wav_read(w, x, sizeof x / sizeof *x);
        pk_wav_close(w);
        pk_cohere_opts o;
        pk_cohere_defaults(&o);
        o.language = strcmp(lang, "-") ? lang : NULL;
        const uint32_t *got;
        const double t0 = pk_os_now();
        const long ng = pk_cohere_run(c, x, n, &o, &got);
        const double dt = pk_os_now() - t0;
        if (ng < 0) {
            fprintf(stderr, "cocheck: %s: the run failed (%ld)\n", wav, ng);
            return 1;
        }
        printf("%s\t", wav);
        for (long i = 0; i < ng; i++)
            printf("%s%u", i ? " " : "", (unsigned)got[i]);
        static char text[1 << 16];
        pk_cohere_text(m, got, (size_t)ng, text, sizeof text);
        printf("\t%s", text);
        double sum = 0;
        size_t flips = 0;
        if (pk_cohere_score(c, x, n, &o, ref, nref, &sum, &flips) < 0) {
            fprintf(stderr, "cocheck: %s: the scoring failed\n", wav);
            return 1;
        }
        printf("\t%.6f\t%zu\t%zu\t%.4f\t", sum, flips, nref + 1, dt);
        /* the reference's tokens' words and times, the chunk as the scoring heard it */
        const pk_cohere_word *words;
        const long nw = pk_cohere_align(c, &o, ref, nref, NULL, &words);
        if (nw < 0) {
            fprintf(stderr, "cocheck: %s: the alignment failed\n", wav);
            return 1;
        }
        for (long i = 0; i < nw; i++)
            printf("%s%u:%u:%d:%d", i ? " " : "", (unsigned)words[i].first, (unsigned)words[i].count,
                   (int)words[i].start, (int)words[i].end);
        printf("\n");
        fflush(stdout);
    }
    pk_cohere_free(c);
    pk_model_free(m);
    return 0;
}
