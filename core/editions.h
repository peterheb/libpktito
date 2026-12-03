/* The editions of each model, as models.json catalogs them: the files one
 * kind of hardware runs a model from, and the rule that picks one for a
 * device (fit, choose), the same as pktito-app's editions.rs. pktito-c's
 * `models` and its slim model's encoder come from here. tests/editions.tsv
 * holds both implementations to the same answers. Not the library's:
 * core/pktito.h has none of it. */
#ifndef PK_EDITIONS_H
#define PK_EDITIONS_H

#include <stdint.h>

/* a file models.pktito.net serves, at its base, the first 12 digits of the
 * SHA-256, a slash and the name */
typedef struct {
    const char *file;
    uint64_t bytes;
    const char *sha256;
} ed_part;

enum { ED_CPU, ED_COREML, ED_QNN };
enum { ED_TRANSCRIBE, ED_DIARIZE, ED_EMBED };
/* stable: offered and chosen by default. preview: listed by pktito-c
 * models --all, and run only when named */
enum { ED_STABLE, ED_PREVIEW };

typedef struct {
    const char *id;                   /* "cpu", "coreml", "qnn-sm8650" */
    const char *about;                /* the hardware it runs on, in words */
    int kind;                         /* ED_CPU, ED_COREML or ED_QNN */
    int status;                       /* its own: ED_PREVIEW where models.json says so;
                                         its model's is the model's */
    const char *needs;                /* the lowest pktito that runs it, its own or its
                                         model's; NULL: any */
    int macos[2], ios[2];             /* Core ML's: the systems it needs */
    const char *chip;                 /* QNN's name for its chip, as pk_qnn_chip */
    const char *const *systems;       /* QNN's: the systems it runs on, NULL-ended */
    ed_part model;                    /* the whole .pkf for the CPU's, else the slim one */
    ed_part encoder;                  /* the NPU's; file NULL for the CPU's */
    const char *note;                 /* what models.json says of it, or NULL */
} ed_edition;

typedef struct {
    const char *name, *about;
    int task, status;                 /* ED_TRANSCRIBE, ED_DIARIZE or ED_EMBED; ED_STABLE or ED_PREVIEW */
    const char *needs;                /* the lowest pktito that loads its files; NULL: any */
    const ed_edition *editions;
    int n_editions;
} ed_model;

/* core/catalog.c, written from models.json by tools/catalog.py */
extern const char ed_base[];
extern const ed_model ed_catalog[];
extern const int ed_n_models;

/* a device as the rule sees it: its system (as Rust's std::env::consts::OS
 * names them), its version, and QNN's name for its NPU, "" for none */
typedef struct {
    char system[16];
    int os[2];
    char qnn[64];
} ed_device;

/* How well e fits d: 3 Core ML on a system at its floor or later, or QNN
 * for d's chip exactly; 2 QNN for another chip of the same Hexagon with no
 * more VTCM, on one of e's systems; 1 the CPU's, always; 0 none */
int ed_fit(const ed_edition *e, const ed_device *d);

/* a's order against b's, as versions: "0.9.10" is above "0.9.8". <0, 0 or
 * >0, as strcmp */
int ed_version_cmp(const char *a, const char *b);

/* Whether e may run: never what needs a newer pktito than this one
 * (PKTITO_VERSION), nor an edition that is a preview itself; a preview
 * model's editions only where named, its file given outright (-m). */
int ed_may(const ed_model *m, const ed_edition *e, int named);

/* m's edition for d: of the editions ed_may lets run and can_run takes
 * (NULL for all), the one that fits best. Two at the top is the catalog's
 * mistake (tests/editioncheck looks for one), and the first is taken. NULL
 * when none may: a preview model not named, or one too new. */
const ed_edition *ed_choose(const ed_model *m, const ed_device *d, int (*can_run)(const ed_edition *), int named);

/* m's CPU edition: every model has one (tools/catalog.py) */
const ed_edition *ed_cpu(const ed_model *m);

/* the model of that name, or NULL */
const ed_model *ed_find(const char *name);

/* this machine, as far as it can tell: its system and version, and QNN's
 * chip where qnn_chip is given and finds one */
void ed_this_device(ed_device *d, int (*qnn_chip)(char *chip, unsigned cap));

#endif
