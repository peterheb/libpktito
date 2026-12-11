/* core/editions.h: which edition of a model a device runs, as pktito-app's
 * editions.rs has it, and this machine as that rule sees it */
#include "editions.h"
#include "pktito.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#endif
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

/* a chip's five numbers in QNN's words (soc,arch,vtcm,dlbc,signed): 1, or
 * 0 for anything else */
static int numbers(const char *chip, unsigned long long n[5]) {
    for (int i = 0; i < 5; i++) {
        char *end;
        if (*chip < '0' || *chip > '9')
            return 0;
        n[i] = strtoull(chip, &end, 10);
        if (*end != (i < 4 ? ',' : '\0'))
            return 0;
        chip = end + 1;
    }
    return 1;
}

static int on(const char *const *systems, const char *system) {
    for (; systems && *systems; systems++)
        if (!strcmp(*systems, system))
            return 1;
    return 0;
}

static int at_least(const int os[2], const int floor[2]) {
    return os[0] > floor[0] || (os[0] == floor[0] && os[1] >= floor[1]);
}

int ed_fit(const ed_edition *e, const ed_device *d) {
    switch (e->kind) {
    case ED_CPU:
        return 1;
    case ED_COREML:
        if (!strcmp(d->system, "macos"))
            return at_least(d->os, e->macos) ? 3 : 0;
        if (!strcmp(d->system, "ios"))
            return at_least(d->os, e->ios) ? 3 : 0;
        return 0;
    case ED_QNN: {
        unsigned long long mine[5], its[5];
        if (!d->qnn[0] || !on(e->systems, d->system))
            return 0;
        if (!strcmp(d->qnn, e->chip))
            return 3;
        /* another SoC of the same Hexagon, whose graph needs no more VTCM
         * than this one has: snappy's QNN on Windows names no SoC
         * (2147483647,73,8,1,1) and runs the X1E80100's graph */
        return numbers(d->qnn, mine) && numbers(e->chip, its) && mine[1] == its[1] && its[2] <= mine[2] ? 2 : 0;
    }
    }
    return 0;
}

int ed_version_cmp(const char *a, const char *b) {
    while (*a || *b) {
        char *ea, *eb;
        const unsigned long x = strtoul(a, &ea, 10), y = strtoul(b, &eb, 10);
        if (x != y)
            return x < y ? -1 : 1;
        a = *ea == '.' ? ea + 1 : ea + strlen(ea);   /* "0.9" is "0.9.0", "1.0.0-rc.1" "1.0.0" */
        b = *eb == '.' ? eb + 1 : eb + strlen(eb);
    }
    return 0;
}

int ed_may(const ed_model *m, const ed_edition *e, int named) {
    if (e->needs && ed_version_cmp(e->needs, PKTITO_VERSION) > 0)
        return 0;
    return e->status == ED_STABLE && (m->status == ED_STABLE || named);
}

const ed_edition *ed_choose(const ed_model *m, const ed_device *d, int (*can_run)(const ed_edition *), int named) {
    const ed_edition *top = NULL, *cpu = NULL;
    int best = 0;
    for (int i = 0; i < m->n_editions; i++) {
        const ed_edition *e = &m->editions[i];
        if (!ed_may(m, e, named))
            continue;
        if (e->kind == ED_CPU)
            cpu = e;
        if (can_run && !can_run(e))
            continue;
        const int f = ed_fit(e, d);
        if (f > best)
            best = f, top = e;
    }
    return top ? top : cpu;
}

const ed_measured *ed_row(const ed_model *m, const char *language) {
    for (int i = 0; i < m->n_measured; i++)
        if (!strcmp(m->measured[i].language, language))
            return &m->measured[i];
    return NULL;
}

int ed_withholds(const ed_model *m, const char *language) {
    for (const char *const *w = m->withheld; w && *w; w++)
        if (!strcmp(*w, language))
            return 1;
    return 0;
}

/* how many languages m is offered for, where language is one of them; 0
 * where it is not */
static int lists(const ed_model *m, const char *language) {
    int n = 0, has = 0;
    for (const char *const *l = m->languages; l && *l; l++)
        if (!ed_withholds(m, *l))
            n++, has |= !strcmp(*l, language);
    return has ? n : 0;
}

static uint64_t download(const ed_edition *e) { return e->model.bytes + (e->encoder.file ? e->encoder.bytes : 0); }

/* Whether a was released after b: 1, -1 for before, 0 where they cannot
 * be told apart. A model with no date is before any with one; a month and
 * a day in it ("2025-08", "2025-08-14") are not told apart. */
static int newer(const char *a, const char *b) {
    if (!a || !b)
        return (a != NULL) - (b != NULL);
    const size_t la = strlen(a), lb = strlen(b);
    const int c = strncmp(a, b, la < lb ? la : lb);
    return (c > 0) - (c < 0);
}

/* ed_best's rule among the models picked as `pick`: the lowest measured
 * rate and the smallest download within ED_BEST_SPREAD of it, or without
 * rows the most languages, the latest released, the smallest download */
static const ed_model *best_of(const ed_model *catalog, int n, int pick, const char *language,
                               const ed_device *d, int (*can_run)(const ed_edition *)) {
    /* the lowest rate of those that may be chosen, for the spread to be from */
    double low = -1;
    for (int i = 0; i < n; i++) {
        const ed_model *m = &catalog[i];
        const ed_measured *r = ed_row(m, language);
        if (m->task == ED_TRANSCRIBE && m->pick == pick && r && lists(m, language)
            && ed_choose(m, d, can_run, 0) && (low < 0 || r->rate < low))
            low = r->rate;
    }
    const ed_model *best = NULL;
    uint64_t best_bytes = 0;
    double best_rate = 0;
    int best_langs = 0;
    const char *best_at = NULL;
    for (int i = 0; i < n; i++) {
        const ed_model *m = &catalog[i];
        const int langs = lists(m, language);
        const ed_edition *e =
            m->task == ED_TRANSCRIBE && m->pick == pick && langs ? ed_choose(m, d, can_run, 0) : NULL;
        if (!e)
            continue;
        const uint64_t bytes = download(e);
        if (low >= 0) {             /* by the rows */
            const ed_measured *r = ed_row(m, language);
            if (!r || r->rate > low + ED_BEST_SPREAD)
                continue;
            if (!best || bytes < best_bytes || (bytes == best_bytes && r->rate < best_rate))
                best = m, best_bytes = bytes, best_rate = r->rate;
        } else {                    /* by what the models say of themselves */
            const int later = best ? newer(m->released, best_at) : 0;
            if (!best || langs > best_langs || (langs == best_langs && (later > 0 || (!later && bytes < best_bytes))))
                best = m, best_bytes = bytes, best_langs = langs, best_at = m->released;
        }
    }
    return best;
}

/* the model models.json's picks start a device of class on in language,
 * where it is one of catalog's n and may run on d: NULL where none is */
static const ed_model *picked_of(const ed_model *catalog, int n, int class, const char *language,
                                 const ed_device *d, int (*can_run)(const ed_edition *)) {
    for (int i = 0; i < n; i++) {
        const char *const *in = catalog[i].picked[class];
        for (; in && *in; in++)
            if (!strcmp(*in, language))
                return ed_choose(&catalog[i], d, can_run, 0) ? &catalog[i] : NULL;
    }
    return NULL;
}

/* d's pick: a phone's for a phone, a computer's for a computer, but a
 * phone's for a computer ED_SMALL_CORES calls small where the computer's
 * pick would run on its CPU alone */
static const ed_model *picked(const ed_model *catalog, int n, const char *language, const ed_device *d,
                              int (*can_run)(const ed_edition *)) {
    if (!strcmp(d->system, "android") || !strcmp(d->system, "ios"))
        return picked_of(catalog, n, ED_PHONE, language, d, can_run);
    const ed_model *m = picked_of(catalog, n, ED_COMPUTER, language, d, can_run);
    if (m && d->cores > 0 && d->cores < ED_SMALL_CORES && !d->gpu &&
        ed_choose(m, d, can_run, 0)->kind == ED_CPU) {
        const ed_model *small = picked_of(catalog, n, ED_PHONE, language, d, can_run);
        if (small)
            return small;
    }
    return m;
}

const ed_model *ed_best(const ed_model *catalog, int n, const char *language, const ed_device *d,
                        int (*can_run)(const ed_edition *)) {
    const ed_model *pick = picked(catalog, n, language, d, can_run);
    if (pick)
        return pick;
    const ed_model *def = best_of(catalog, n, ED_PICK_DEFAULT, language, d, can_run);
    const ed_model *fill = best_of(catalog, n, ED_PICK_FILL, language, d, can_run);
    if (!def)
        return fill ? fill : best_of(catalog, n, ED_PICK_MANUAL, language, d, can_run);
    const ed_measured *rd = ed_row(def, language), *rf = fill ? ed_row(fill, language) : NULL;
    return rd && rf && rf->rate < rd->rate ? fill : def;
}

const ed_edition *ed_cpu(const ed_model *m) {
    for (int i = 0; i < m->n_editions; i++)
        if (m->editions[i].kind == ED_CPU)
            return &m->editions[i];
    return NULL;
}

const ed_model *ed_find(const char *name) {
    for (int i = 0; i < ed_n_models; i++)
        if (!strcmp(ed_catalog[i].name, name))
            return &ed_catalog[i];
    return NULL;
}

void ed_this_device(ed_device *d, int (*qnn_chip)(char *chip, unsigned cap)) {
    memset(d, 0, sizeof *d);
#if defined(__APPLE__) && TARGET_OS_IPHONE
    const char *system = "ios";
#elif defined(__APPLE__)
    const char *system = "macos";
#elif defined(__ANDROID__)
    const char *system = "android";
#elif defined(_WIN32)
    const char *system = "windows";
#elif defined(__linux__)
    const char *system = "linux";
#else
    const char *system = "other";
#endif
    snprintf(d->system, sizeof d->system, "%s", system);
#ifdef __APPLE__
    /* "26.4.1": the major and minor are what Core ML's floors compare */
    char v[32];
    size_t n = sizeof v;
    if (!sysctlbyname("kern.osproductversion", v, &n, NULL, 0))
        sscanf(v, "%d.%d", &d->os[0], &d->os[1]);
#elif defined(__ANDROID__)
    char v[PROP_VALUE_MAX];
    if (__system_property_get("ro.build.version.sdk", v) > 0)
        d->os[0] = atoi(v);
#endif
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    d->cores = (int)si.dwNumberOfProcessors;
#elif defined(_SC_NPROCESSORS_ONLN)
    const long cores = sysconf(_SC_NPROCESSORS_ONLN);
    d->cores = cores > 0 ? (int)cores : 0;
#endif
    if (qnn_chip && qnn_chip(d->qnn, sizeof d->qnn))
        d->qnn[0] = 0;
}
