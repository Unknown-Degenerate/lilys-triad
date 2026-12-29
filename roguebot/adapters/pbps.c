#include "pbps.h"
#include <string.h>
_Static_assert(PBPS_INTERVAL >= PBPS_SHORT && PBPS_INTERVAL < PBPS_LONG, "invalid PBPS interval");
size_t pbps_size(void) { return sizeof(pbps); }
unsigned int pbps_interval(void) { return PBPS_INTERVAL; }
/* Progress is a cumulative counter starting at reset, including the first action. */
void pbps_init(pbps *p) { memset(p, 0, sizeof(*p)); }
static int cycle(const pbps *p)
{
    unsigned int period, i, a, b;
    int match, varied;
    for (period = 2; period <= PBPS_SHORT / 3; ++period) {
        match = 1; varied = 0;
        for (i = 0; i < 3 * period; ++i) {
            a = (p->pos + PBPS_SHORT - 1 - i) % PBPS_SHORT;
            b = (p->pos + PBPS_SHORT - 1 - (i % period)) % PBPS_SHORT;
            if (p->history[a].exempt || p->history[a].state != p->history[b].state || p->history[a].action != p->history[b].action || p->history[a].progress != p->history[b].progress) { match = 0; break; }
            if (p->history[a].state != p->history[(p->pos + PBPS_SHORT - 1) % PBPS_SHORT].state) varied = 1;
        }
        if (match && varied) return 1;
    }
    return 0;
}
unsigned int pbps_step(pbps *p, pbps_sample s)
{
    unsigned int flags = 0, i;
    int unchanged = 1;
    if (s.progress > p->last_progress) { p->progressed = 1; p->last_progress = s.progress; }
    p->history[p->pos] = s;
    p->pos = (p->pos + 1) % PBPS_SHORT;
    if (p->count < PBPS_SHORT) ++p->count;
    ++p->steps;
    /* Seal each 250-step window. Later progress belongs to the next one. */
    if (p->steps % PBPS_LONG == 0) {
        p->completed_progress = p->progressed;
        p->progressed = 0;
        p->long_pending = 1;
    }
    if (p->steps % PBPS_INTERVAL != 0) return 0;
    if (p->count == PBPS_SHORT) {
        for (i = 0; i < PBPS_SHORT; ++i) {
            if (p->history[i].exempt || p->history[i].state != s.state || p->history[i].progress != s.progress) { unchanged = 0; break; }
        }
        if (unchanged) flags |= PBPS_STATIC;
        else if (cycle(p)) flags |= PBPS_CYCLE;
        if (flags) { if (p->short_strikes < 3) ++p->short_strikes; }
        else p->short_strikes = 0;
        if (p->short_strikes >= 3) flags |= PBPS_RESET;
    }
    if (p->long_pending) {
        p->long_pending = 0;
        if (!p->completed_progress) {
            flags |= PBPS_STAGNANT;
            if (p->long_strikes < 2) ++p->long_strikes;
            if (p->long_strikes >= 2) flags |= PBPS_RESET;
        } else p->long_strikes = 0;
    }
    return flags;
}
