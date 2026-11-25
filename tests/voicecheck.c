/* voicecheck: pk_voice_clips, pk_voice_profile and pk_voice_name
 * (core/voices.c) on stretches and embeddings made up to sit on each side
 * of the rule's edges. No model, no audio.
 *
 *   tests/voicecheck     exit 0 if every check holds */
#include "pktito.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int fails;
#define CHECK(c, ...)                                                                                        \
    do {                                                                                                     \
        if (!(c)) {                                                                                          \
            fails++;                                                                                         \
            printf("voicecheck: FAIL line %d: ", __LINE__);                                                  \
            printf(__VA_ARGS__);                                                                             \
            putchar('\n');                                                                                   \
        }                                                                                                    \
    } while (0)

#define SR  16000
#define DIM 4

/* A unit vector at cosine c to axis 0, the rest along axis `off`. */
static void at(float *v, double c, int off) {
    memset(v, 0, DIM * sizeof *v);
    v[0] = (float)c;
    v[off] = (float)sqrt(1 - c * c);
}

static void clips(void) {
    pk_spk_seg s[] = {
        {0 * SR, 10 * SR, 0},           /* clean: one clip at 0.25 s */
        {10 * SR, 14 * SR, 1},          /* 4 s: too short */
        {14 * SR, 18 * SR + SR / 2, 0}, /* 4.5 s exactly: long enough */
        {20 * SR, 30 * SR, 0},          /* overlapped by speaker 1 at 23 s */
        {23 * SR, 24 * SR, 1},
        {24 * SR, 30 * SR, 1},          /* speaker 1's only long one, but 0 overlaps it */
    };
    int64_t st[8];
    size_t  n = pk_voice_clips(s, 6, 0, 8, st);
    CHECK(n == 2, "speaker 0: %zu clips, want 2", n);
    CHECK(n >= 2 && st[0] == SR / 4 && st[1] == 14 * SR + SR / 4, "speaker 0's starts %lld %lld", (long long)st[0],
          (long long)st[1]);
    n = pk_voice_clips(s, 6, 1, 8, st);
    CHECK(n == 0, "speaker 1: %zu clips, want 0", n);

    /* 20 clean stretches, 8 taken: the (i 20 / 8)th, as excerpts were picked for the test */
    pk_spk_seg many[20];
    for (int i = 0; i < 20; i++)
        many[i] = (pk_spk_seg){(int64_t)i * 10 * SR, (int64_t)i * 10 * SR + 5 * SR, 0};
    n = pk_voice_clips(many, 20, 0, 8, st);
    CHECK(n == 8, "20 stretches, max 8: %zu", n);
    static const int want[8] = {0, 2, 5, 7, 10, 12, 15, 17};
    for (size_t i = 0; i < n; i++)
        CHECK(st[i] == (int64_t)want[i] * 10 * SR + SR / 4, "clip %zu at %lld, want stretch %d", i,
              (long long)st[i], want[i]);
}

static void name(void) {
    float people[2 * DIM], x[4 * DIM];
    at(people, 1, 1);           /* person 0: axis 0 */
    at(people + DIM, 0, 3);     /* person 1: axis 3 */

    /* three clips clearly person 0's */
    for (int i = 0; i < 3; i++)
        at(x + i * DIM, 0.6, 1);
    CHECK(pk_voice_name(x, 3, people, 2, DIM) == 0, "three clips at 0.6: person 0");
    /* just under the cutoff: no one */
    for (int i = 0; i < 3; i++)
        at(x + i * DIM, PK_VOICE_CUTOFF - 0.001, 1);
    CHECK(pk_voice_name(x, 3, people, 2, DIM) == -1, "under the cutoff names no one");
    /* one clip is not enough, however near */
    at(x, 0.9, 1);
    CHECK(pk_voice_name(x, 1, people, 2, DIM) == -1, "one clip names no one");
    /* two of four is not more than half */
    at(x, 0.6, 1), at(x + DIM, 0.6, 1), at(x + 2 * DIM, 0.1, 1), at(x + 3 * DIM, 0.1, 1);
    CHECK(pk_voice_name(x, 4, people, 2, DIM) == -1, "two votes of four names no one");
    /* two of three is */
    CHECK(pk_voice_name(x, 3, people, 2, DIM) == 0, "two votes of three: person 0");
    /* the margin: near both people, by less than 0.05, gives no vote */
    float y[DIM] = {0.55f, 0, 0, 0.53f};
    double l = sqrt(0.55 * 0.55 + 0.53 * 0.53);
    y[0] /= (float)l, y[3] /= (float)l;
    float yy[3 * DIM];
    for (int i = 0; i < 3; i++)
        memcpy(yy + i * DIM, y, sizeof y);
    CHECK(pk_voice_name(yy, 3, people, 2, DIM) == -1, "within the margin of two people names no one");
    CHECK(pk_voice_name(yy, 3, people, 1, DIM) == 0, "one person saved: no runner-up to be near");
    /* votes split between the two people, a majority for neither */
    at(x, 0.7, 1), at(x + DIM, 0.7, 1);
    float z[DIM];
    at(z, 0, 3);
    memcpy(x + 2 * DIM, z, sizeof z), memcpy(x + 3 * DIM, z, sizeof z);
    CHECK(pk_voice_name(x, 4, people, 2, DIM) == -1, "two and two names no one");
    /* the majority found when it is not the first vote */
    memcpy(x, z, sizeof z);
    at(x + DIM, 0.7, 1), at(x + 2 * DIM, 0.7, 1);
    CHECK(pk_voice_name(x, 3, people, 2, DIM) == 0, "the majority after another's vote");
    CHECK(pk_voice_name(x, 3, people, 0, DIM) == -1, "no one saved names no one");
}

static void profile(void) {
    float c[2 * DIM], p[DIM];
    at(c, 1, 1), at(c + DIM, 0, 1);
    pk_voice_profile(c, 2, DIM, p);
    double len = 0;
    for (int d = 0; d < DIM; d++)
        len += (double)p[d] * p[d];
    CHECK(fabs(len - 1) < 1e-6, "profile's length %f", len);
    CHECK(fabsf(p[0] - p[1]) < 1e-6f && p[2] == 0, "profile halfway between its clips");
}

int main(void) {
    clips();
    name();
    profile();
    if (fails)
        return 1;
    printf("voicecheck: ok\n");
    return 0;
}
