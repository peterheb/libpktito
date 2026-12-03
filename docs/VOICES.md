# Voices across recordings

The diarizer numbers a recording's speakers in the order they first speak;
the numbers mean nothing in the next recording. To name a speaker in a new
recording as someone already named, the app saves people's voices as
speaker embeddings (core/embed.c, ReDimNet2 B2) and asks core/voices.c
whether a new speaker is one of them. This is speaker grouping with
embeddings: a saved person's clip is compared with the new speaker's clips,
and an answer of no one is the safe answer, since it leaves the person to
say who it is.

## The rule

- **Clips**: 4 s of the speaker, 0.25 s into a stretch of at least 4.5 s
  that no other speaker's stretch overlaps; at most eight, spread evenly
  over the recording (`pk_voice_clips`). A speaker with fewer than two is
  never named.
- **A vote**: each clip votes for the saved person whose profile it is
  nearest, when its cosine is over 0.46 and 0.05 over the next person's
  (`PK_VOICE_CUTOFF`, `PK_VOICE_MARGIN`).
- **A name**: the person at least two clips and more than half of them
  voted for (`pk_voice_name`).
- **A profile**: one clip of the person, the first they had; several
  clips' embeddings summed and made length 1 (`pk_voice_profile`).

The clip length, the margin and the votes come from the research that
chose the model (two speakers' embeddings, two models, four lengths). The
cutoff comes from the test below.

## The test (2026-11-25)

106 episodes of two shows (Pivot, Prof G Markets) through
`pktito-c speakers`, 575 speakers, 514 with clips. Each speaker was
labelled from the episode's transcript and title (a host, a guest, an ad,
someone unnamed), and each named person was saved from one clip of the
first episode they speak in: 65 people. Every other speaker was then named
or not against all 65. An episode uploaded twice was counted once, and a
clip played in two episodes (the same recording) was left out.

At the research's cutoff, 0.397, 186 of the 187 speakers who were a saved
person, in another episode, were named, and none as someone else: the
hosts, the returning guests and the stand-in hosts across both shows, with
their different rooms. 33 speakers labelled as someone else, or no one,
were named. Peter listened to each beside the saved person's clip:

| A named speaker's median cosine to the person | Heard as                                    |
| --------------------------------------------- | ------------------------------------------- |
| 0.41-0.45                                     | 4 someone else (three ads, a movie trailer) |
| 0.49-0.76                                     | 27 the same person, 2 unsure (0.62, 0.69)   |

The 27 were labelling's misses, not the model's: ads the hosts read
themselves, labelled as ads, and second guests the transcript never named,
whom the model named as the returning guest they were. The cutoff, 0.46,
is the middle of the gap between them:

| Cutoff | Returning speakers named | Heard as someone else, named |
| ------ | ------------------------ | ---------------------------- |
| 0.397  | 186 of 187               | 4                            |
| 0.45   | 186                      | 0                            |
| 0.46   | 185                      | 0                            |
| 0.50   | 182                      | 0                            |
| 0.55   | 157                      | 0                            |

With three clips saved for each person instead of one, a speaker heard as
someone else was still named at 0.50, and at 0.46 one more that had not
been named before, so not listened to: one clip is the profile.

core/voices.c gives the same names as the test's Python on all 514
speakers, and the same clips for all 575 (a local check: the episodes'
audio and its embeddings stay off the repository).

Not measured: recordings that are not podcasts, a room or microphone
change for the same person beyond the shows' own, children's voices,
languages other than English, and a person saved from a clip of someone
else (the app's ask decides that, not this).
