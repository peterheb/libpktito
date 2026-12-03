/* Voices across recordings: which saved person, if any, a recording's
 * speaker is, from speaker embeddings (core/embed.c).
 *
 * A speaker is heard in a few clean clips: 4 s of their speech, from a
 * stretch of at least 4.5 s that no other voice overlaps, 0.25 s past its
 * start (the diarizer's edges are where a turn's first word is lost or the
 * last speaker's breath is in it). Each clip votes for the saved person
 * whose embedding is nearest, when it is near enough and clearly nearer
 * than the next; the speaker takes a name that at least two clips and more
 * than half of them voted for. One loud clip or an even split names no
 * one, and naming no one is always the safe answer: the person is asked.
 *
 * The clip length, the margin and the votes come from the research that
 * chose the model; the cutoff from a test with many saved people
 * (docs/VOICES.md, 2026-11-25): 106 episodes of two podcasts, 65 people
 * each saved from one clip of the first episode they speak in, every other
 * speaker named or not. Peter listened to each of the 33 speakers named
 * against their label: the 4 he heard as someone else scored 0.41-0.45,
 * the 27 he heard as the same person 0.49-0.76. The cutoff is the middle
 * of that gap; with it, 185 of the 187 returning speakers were named, and
 * none wrongly. */
#include "pktito.h"

#include <math.h>
#include <string.h>

/* At 16 kHz, the diarizer's rate (pk_spk_seg is in its samples). */
#define CLIP   (4 * 16000)
#define INTO   (16000 / 4)
#define LEAST  (CLIP + 2 * INTO)

size_t pk_voice_clips(const pk_spk_seg *s, size_t n, int32_t speaker, size_t max, int64_t *starts) {
    /* The candidates first, in order; then, if there are more than max,
     * max of them spread evenly over the recording. Two passes keep this
     * from needing memory of its own. */
    size_t c = 0;
    for (int pass = 0; pass < 2; pass++) {
        size_t k = 0, taken = 0;
        for (size_t i = 0; i < n; i++) {
            if (s[i].speaker != speaker || s[i].end - s[i].start < LEAST)
                continue;
            int64_t a = s[i].start + INTO, b = a + CLIP;
            int     clean = 1;
            for (size_t j = 0; j < n && clean; j++)
                if (s[j].speaker != speaker && s[j].start < b && s[j].end > a)
                    clean = 0;
            if (!clean)
                continue;
            if (pass == 0) {
                c++;
            } else if (c <= max) {
                starts[taken++] = a;
            } else if (taken < max && k == taken * c / max) {
                starts[taken++] = a;
            }
            k++;
        }
        if (pass == 1)
            return taken;
    }
    return 0;
}

void pk_voice_profile(const float *clips, size_t n, int dim, float *out) {
    memset(out, 0, (size_t)dim * sizeof *out);
    for (size_t i = 0; i < n; i++)
        for (int d = 0; d < dim; d++)
            out[d] += clips[i * (size_t)dim + d];
    double len = 0;
    for (int d = 0; d < dim; d++)
        len += (double)out[d] * out[d];
    if (len > 0)
        for (int d = 0; d < dim; d++)
            out[d] = (float)(out[d] / sqrt(len));
}

static double cosine(const float *a, const float *b, int dim) {
    double s = 0;
    for (int d = 0; d < dim; d++)
        s += (double)a[d] * b[d];
    return s;
}

/* Whom clip x votes for: the nearest person, if over the cutoff and the
 * margin ahead of the next (or the only one saved); -1 for no vote. */
static long vote(const float *x, const float *people, size_t n_people, int dim) {
    double best = -2, second = -1;
    size_t who = 0;
    for (size_t p = 0; p < n_people; p++) {
        double c = cosine(x, people + p * (size_t)dim, dim);
        if (c > best) {
            second = p ? best : second, best = c, who = p;
        } else if (c > second) {
            second = c;
        }
    }
    return best > PK_VOICE_CUTOFF && best - second >= PK_VOICE_MARGIN ? (long)who : -1;
}

int pk_voice_name(const float *clips, size_t n, const float *people, size_t n_people, int dim) {
    if (n < 2 || n_people == 0)
        return -1;
    /* A name needs more than half the clips' votes, so it is the majority
     * vote if there is one (Boyer and Moore's: the one candidate left when
     * each vote cancels a different one), counted again to see that it is.
     * No memory, and each clip compared with the people twice. */
    long   cand = -1;
    size_t lead = 0;
    for (size_t i = 0; i < n; i++) {
        long v = vote(clips + i * (size_t)dim, people, n_people, dim);
        if (lead == 0)
            cand = v, lead = 1;
        else
            lead += v == cand ? 1 : (size_t)-1;
    }
    if (cand < 0)
        return -1;
    size_t votes = 0;
    for (size_t i = 0; i < n; i++)
        votes += vote(clips + i * (size_t)dim, people, n_people, dim) == cand;
    return votes >= 2 && votes * 2 > n ? (int)cand : -1;
}
