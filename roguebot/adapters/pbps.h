#ifndef PBPS_H
#define PBPS_H
#include <stddef.h>
#define PBPS_INTERVAL 90
#define PBPS_SHORT 50
#define PBPS_LONG 250
#define PBPS_CYCLE 1u
#define PBPS_STATIC 2u
#define PBPS_STAGNANT 4u
#define PBPS_RESET 8u
/* State: semantic fingerprint, excluding animations and clocks.
 * progress: cumulative meaningful progress events, monotonic per episode.
 * exempt: legitimate temporary inactivity, e.g. productive resting.
 * One call per actual environment step, not per rendered frame. */
typedef struct { unsigned long state; unsigned long progress; int action; int exempt; } pbps_sample;
typedef struct {
    pbps_sample history[PBPS_SHORT];
    unsigned long steps, last_progress;
    unsigned int pos, count, short_strikes, long_strikes;
    int progressed, long_pending, completed_progress;
} pbps;
size_t pbps_size(void);
unsigned int pbps_interval(void);
void pbps_init(pbps *p);
unsigned int pbps_step(pbps *p, pbps_sample s);
#endif
