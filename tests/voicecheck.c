/* voicecheck: pk_voice_clips, pk_voice_first, pk_voice_profile and pk_voice_name
 * (core/voices.c) on stretches and embeddings made up to sit on each side
 * of the rule's edges, with a profile a person and with several. No model,
 * no audio.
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

/* A unit vector with cosines c0, c1 and c3 to axes 0, 1 and 3, the rest of
 * its length along axis 2, which no profile below is on. */
static void near(float *v, double c0, double c1, double c3) {
    v[0] = (float)c0, v[1] = (float)c1, v[3] = (float)c3;
    v[2] = (float)sqrt(1 - c0 * c0 - c1 * c1 - c3 * c3);
}

/* Every profile its own person: the rule as the cutoff's test had it. */
static void name(void) {
    float people[2 * DIM], x[4 * DIM];
    static const int32_t own[2] = { 0, 1 };
    at(people, 1, 1);           /* person 0: axis 0 */
    at(people + DIM, 0, 3);     /* person 1: axis 3 */

    /* three clips clearly person 0's */
    for (int i = 0; i < 3; i++)
        at(x + i * DIM, 0.6, 1);
    CHECK(pk_voice_name(x, 3, people, own, 2, DIM) == 0, "three clips at 0.6: person 0");
    /* just under the cutoff: no one */
    for (int i = 0; i < 3; i++)
        at(x + i * DIM, PK_VOICE_CUTOFF - 0.001, 1);
    CHECK(pk_voice_name(x, 3, people, own, 2, DIM) == -1, "under the cutoff names no one");
    /* one clip is not enough, however near */
    at(x, 0.9, 1);
    CHECK(pk_voice_name(x, 1, people, own, 2, DIM) == -1, "one clip names no one");
    /* two of four is not more than half */
    at(x, 0.6, 1), at(x + DIM, 0.6, 1), at(x + 2 * DIM, 0.1, 1), at(x + 3 * DIM, 0.1, 1);
    CHECK(pk_voice_name(x, 4, people, own, 2, DIM) == -1, "two votes of four names no one");
    /* two of three is */
    CHECK(pk_voice_name(x, 3, people, own, 2, DIM) == 0, "two votes of three: person 0");
    /* the margin: near both people, by less than 0.05, gives no vote */
    float y[DIM] = {0.55f, 0, 0, 0.53f};
    double l = sqrt(0.55 * 0.55 + 0.53 * 0.53);
    y[0] /= (float)l, y[3] /= (float)l;
    float yy[3 * DIM];
    for (int i = 0; i < 3; i++)
        memcpy(yy + i * DIM, y, sizeof y);
    CHECK(pk_voice_name(yy, 3, people, own, 2, DIM) == -1, "within the margin of two people names no one");
    CHECK(pk_voice_name(yy, 3, people, own, 1, DIM) == 0, "one person saved: no runner-up to be near");
    /* votes split between the two people, a majority for neither */
    at(x, 0.7, 1), at(x + DIM, 0.7, 1);
    float z[DIM];
    at(z, 0, 3);
    memcpy(x + 2 * DIM, z, sizeof z), memcpy(x + 3 * DIM, z, sizeof z);
    CHECK(pk_voice_name(x, 4, people, own, 2, DIM) == -1, "two and two names no one");
    /* the majority found when it is not the first vote */
    memcpy(x, z, sizeof z);
    at(x + DIM, 0.7, 1), at(x + 2 * DIM, 0.7, 1);
    CHECK(pk_voice_name(x, 3, people, own, 2, DIM) == 0, "the majority after another's vote");
    CHECK(pk_voice_name(x, 3, people, own, 0, DIM) == -1, "no one saved names no one");
    /* the name is the caller's number for the person, not the profile's place */
    static const int32_t ids[2] = { 40, 7 };
    CHECK(pk_voice_name(x, 3, people, ids, 2, DIM) == 40, "the person's number: 40");
    /* and a profile that is no one's (a negative number) is never the name */
    static const int32_t none[2] = { -3, 7 };
    CHECK(pk_voice_name(x, 3, people, none, 2, DIM) == -1, "a negative person names no one");
}

/* A person with several profiles: axes 0 and 1 are person 5's two voices,
 * axis 3 is person 9's, in every order the three can be saved in. */
static void several(void) {
    static const int order[6][3] = { {0, 1, 3}, {0, 3, 1}, {1, 0, 3}, {1, 3, 0}, {3, 0, 1}, {3, 1, 0} };
    for (int o = 0; o < 6; o++) {
        float   prof[3 * DIM], x[4 * DIM];
        int32_t who[3];
        for (int k = 0; k < 3; k++) {
            memset(prof + k * DIM, 0, DIM * sizeof *prof);
            prof[k * DIM + order[o][k]] = 1;
            who[k] = order[o][k] == 3 ? 9 : 5;
        }
        /* near both of person 5's voices, 0.02 apart: each was the other's
         * runner-up, and is not now */
        for (int i = 0; i < 3; i++)
            near(x + i * DIM, 0.60, 0.58, 0.20);
        CHECK(pk_voice_name(x, 3, prof, who, 3, DIM) == 5, "order %d: a person's two voices do not cancel", o);
        static const int32_t each[3] = { 0, 1, 2 };
        CHECK(pk_voice_name(x, 3, prof, each, 3, DIM) == -1, "order %d: two people that near do", o);
        /* the margin is still against the other person, though person 5's
         * second voice comes between or the other person's comes second */
        for (int i = 0; i < 3; i++)
            near(x + i * DIM, 0.60, 0.50, 0.57);
        CHECK(pk_voice_name(x, 3, prof, who, 3, DIM) == -1, "order %d: within the margin of another person", o);
        for (int i = 0; i < 3; i++)
            near(x + i * DIM, 0.55, 0.53, 0.51);
        CHECK(pk_voice_name(x, 3, prof, who, 3, DIM) == -1, "order %d: another person 0.04 behind", o);
        for (int i = 0; i < 3; i++)
            near(x + i * DIM, 0.55, 0.53, 0.49);
        CHECK(pk_voice_name(x, 3, prof, who, 3, DIM) == 5, "order %d: another person 0.06 behind", o);
        /* the other person nearest, person 5's two voices behind: person 9,
         * by the margin over the nearer of the two */
        for (int i = 0; i < 3; i++)
            near(x + i * DIM, 0.40, 0.52, 0.60);
        CHECK(pk_voice_name(x, 3, prof, who, 3, DIM) == 9, "order %d: person 9, 0.08 ahead of the nearer voice", o);
        for (int i = 0; i < 3; i++)
            near(x + i * DIM, 0.40, 0.57, 0.60);
        CHECK(pk_voice_name(x, 3, prof, who, 3, DIM) == -1, "order %d: person 9, 0.03 ahead of it", o);
        /* votes are the person's: two clips near one voice and two near the
         * other are four votes, where neither voice has more than half */
        near(x, 0.70, 0.10, 0.10), near(x + DIM, 0.70, 0.10, 0.10);
        near(x + 2 * DIM, 0.10, 0.70, 0.10), near(x + 3 * DIM, 0.10, 0.70, 0.10);
        CHECK(pk_voice_name(x, 4, prof, who, 3, DIM) == 5, "order %d: votes for two voices are one person's", o);
        CHECK(pk_voice_name(x, 4, prof, each, 3, DIM) == -1, "order %d: and two people's are two and two", o);
        /* the cutoff is each voice's own: 0.45 to both is not 0.46 to one */
        for (int i = 0; i < 3; i++)
            near(x + i * DIM, 0.45, 0.45, 0.10);
        CHECK(pk_voice_name(x, 3, prof, who, 3, DIM) == -1, "order %d: two voices under the cutoff", o);
    }
}

/* The clip a speaker is saved by: the first over the cutoff with at least
 * half of the others. */
static void first(void) {
    float x[5 * DIM];
    /* five clips of one voice: the first */
    for (int i = 0; i < 5; i++)
        at(x + i * DIM, 0.9, 1 + i % 3);
    CHECK(pk_voice_first(x, 5, DIM) == 0, "one voice: its first clip");
    /* the first is someone else's line, the rest the speaker's: the second */
    at(x, 0, 3);
    for (int i = 1; i < 5; i++)
        at(x + i * DIM, 1, 1);
    CHECK(pk_voice_first(x, 5, DIM) == 1, "a stray first clip: the second");
    /* two strays and three of the speaker's: three is over the cutoff with two of four, which is half */
    at(x + DIM, 0, 2);
    CHECK(pk_voice_first(x, 5, DIM) == 2, "two strays of five: the third");
    /* half of the others exactly: clip 0 with clips 1 and 2 of four others */
    at(x, 1, 1), at(x + DIM, 1, 1), at(x + 2 * DIM, 1, 1), at(x + 3 * DIM, 0, 2), at(x + 4 * DIM, 0, 3);
    CHECK(pk_voice_first(x, 5, DIM) == 0, "over the cutoff with two of four others");
    at(x + 2 * DIM, 0, 1);
    CHECK(pk_voice_first(x, 5, DIM) == 0, "with one of four, no clip has half: the first");
    /* each side of the cutoff: the first clip with two others alike, just over it and just under */
    at(x, 1, 1), at(x + DIM, PK_VOICE_CUTOFF + 0.001, 1), at(x + 2 * DIM, PK_VOICE_CUTOFF + 0.001, 1);
    CHECK(pk_voice_first(x, 3, DIM) == 0, "over the cutoff with the others: the first");
    at(x + DIM, PK_VOICE_CUTOFF - 0.001, 1), at(x + 2 * DIM, PK_VOICE_CUTOFF - 0.001, 1);
    CHECK(pk_voice_first(x, 3, DIM) == 1, "under the cutoff with the others: the second");
    CHECK(pk_voice_first(x, 2, DIM) == 0, "two clips under the cutoff of each other: the first");
    CHECK(pk_voice_first(x, 1, DIM) == 0 && pk_voice_first(x, 0, DIM) == 0, "one clip, or none: 0");
    /* three clips: the first far from both, the second near the third */
    at(x, 0, 3), at(x + DIM, 1, 1), at(x + 2 * DIM, 0.9, 1);
    CHECK(pk_voice_first(x, 3, DIM) == 1, "three clips, a stray first: the second");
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
    several();
    first();
    profile();
    if (fails)
        return 1;
    printf("voicecheck: ok\n");
    return 0;
}
