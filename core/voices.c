/* Voices across recordings: which saved person, if any, a recording's
 * speaker is, from speaker embeddings (core/embed.c).
 *
 * A speaker is heard in a few clean clips: 4 s of their speech, from a
 * stretch of at least 4.5 s that no other voice overlaps, 0.25 s past its
 * start (the diarizer's edges are where a turn's first word is lost or the
 * last speaker's breath is in it). A saved person has a profile, one clip
 * of theirs, or several: one more from each recording where the rule did
 * not know them and the user said who it was (another room, another
 * microphone, an ad they read). Each clip of the speaker votes for the
 * person whose profile is nearest, when it is near enough and clearly
 * nearer than anyone else's; the speaker takes a name that at least two
 * clips and more than half of them voted for. One loud clip or an even
 * split names no one, and naming no one is always the safe answer: the
 * person is asked.
 *
 * The clip length, the margin and the votes come from the research that
 * chose the model; the cutoff from a test with many saved people
 * (docs/VOICES.md, 2026-11-25): 106 episodes of two podcasts, 65 people
 * each saved from one clip of the first episode they speak in, every other
 * speaker named or not. Peter listened to each of the 33 speakers named
 * against their label: the 4 he heard as someone else scored 0.41-0.45,
 * the 27 he heard as the same person 0.49-0.76. The cutoff is the middle
 * of that gap; with it, 185 of the 187 returning speakers were named, and
 * none wrongly. Several profiles a person are from the same test gone
 * through as the app is used (docs/VOICES.md, 2026-12-04). */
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

/* The clip to save a speaker by: the first that is their voice, which is
 * the first unless a stretch the diarizer gave them opens on someone
 * else's line. Their voice: over the cutoff with at least half of their
 * other clips, the vote a clip must win to count for a name. Of 274 tracks
 * of known people in the test it is the first clip in 266, the second in
 * 7 and none in 1 (the first, then); saved by their first clip whatever it
 * was, one guest's was the host introducing him, and hosts were named as
 * that guest 20 times in 30 orders of the episodes, and never with this
 * (docs/VOICES.md, 2026-12-04, the first clip that is theirs). */
size_t pk_voice_first(const float *clips, size_t n, int dim) {
    for (size_t i = 0; i < n; i++) {
        size_t near = 0;
        for (size_t j = 0; j < n; j++)
            near += j != i && cosine(clips + i * (size_t)dim, clips + j * (size_t)dim, dim) > PK_VOICE_CUTOFF;
        if (near * 2 + 1 >= n)
            return i;
    }
    return 0;
}

/* Whom clip x votes for: the person of the nearest profile, if it is over
 * the cutoff and the margin ahead of the nearest profile of anyone else
 * (or no one else is saved); -1 for no vote. A person's other profiles are
 * not runners-up: their second voice is near their first, and with the
 * margin against the next profile whoever's it is, people given five
 * voices had 0 of 166 returning speakers named, where this names all 166
 * (docs/VOICES.md, 2026-12-04, the rule as it was). With a profile a
 * person this is the next profile, as the cutoff's test had it.
 *
 * One pass: best is the nearest profile so far and who its person, other
 * the nearest so far of anyone but who. When the nearest changes hands,
 * the old best was nearer than all the rest and is not the new person's,
 * so it is the new other. */
static int32_t vote(const float *x, const float *profiles, const int32_t *person, size_t n, int dim) {
    double  best = -2, other = -1;
    int32_t who = -1;
    for (size_t p = 0; p < n; p++) {
        double c = cosine(x, profiles + p * (size_t)dim, dim);
        if (p && person[p] == who) {
            best = c > best ? c : best;
        } else if (c > best) {
            other = p ? best : other, best = c, who = person[p];
        } else if (c > other) {
            other = c;
        }
    }
    return best > PK_VOICE_CUTOFF && best - other >= PK_VOICE_MARGIN ? who : -1;
}

int32_t pk_voice_name(const float *clips, size_t n, const float *profiles, const int32_t *person,
                      size_t n_profiles, int dim) {
    if (n < 2 || n_profiles == 0)
        return -1;
    /* A name needs more than half the clips' votes, so it is the majority
     * vote if there is one (Boyer and Moore's: the one candidate left when
     * each vote cancels a different one), counted again to see that it is.
     * No memory, and each clip compared with the profiles twice. */
    int32_t cand = -1;
    size_t  lead = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t v = vote(clips + i * (size_t)dim, profiles, person, n_profiles, dim);
        if (lead == 0)
            cand = v, lead = 1;
        else
            lead += v == cand ? 1 : (size_t)-1;
    }
    if (cand < 0)
        return -1;
    size_t votes = 0;
    for (size_t i = 0; i < n; i++)
        votes += vote(clips + i * (size_t)dim, profiles, person, n_profiles, dim) == cand;
    return votes >= 2 && votes * 2 > n ? cand : -1;
}
