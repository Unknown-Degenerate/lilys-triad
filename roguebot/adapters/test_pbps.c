#include "pbps.h"
#include <assert.h>
#include <stdio.h>

int main(void)
{
    pbps p;
    pbps_sample s = {1, 0, 1, 0};
    unsigned int f;
    unsigned long i;
    assert(pbps_interval() == 90 && pbps_size() == sizeof(p));
    pbps_init(&p);
    for (i=1; i<=270; ++i) {
        f = pbps_step(&p, s);
        if (i==90 || i==180) assert(f == PBPS_STATIC);
        else if (i==270) assert(f == (PBPS_STATIC | PBPS_STAGNANT | PBPS_RESET));
        else assert(f == 0);
    }
    pbps_init(&p);
    for (i=1; i<=90; ++i) {
        s.state = i%2; s.action = (int)(i%2);
        assert(pbps_step(&p, s) == (i == 90 ? PBPS_CYCLE : 0));
    }
    pbps_init(&p);
    for (i=1; i<=540; ++i) {
        s.state = i;
        f = pbps_step(&p, s);
        if (i == 270) assert(f == PBPS_STAGNANT);
        else if (i == 540) assert(f == (PBPS_STAGNANT | PBPS_RESET));
        else assert(f == 0);
    }
    /* The second window has progress. The first is complete before step 251. */
    pbps_init(&p);
    for (i=1; i<=540; ++i) {
        s.state = i;
        s.progress = i >= 251;
        assert(pbps_step(&p,s) == (i == 270 ? PBPS_STAGNANT : 0));
    }
    pbps_init(&p);
    for (i=1; i<=540; ++i) {
        s.state = 1;
        s.progress = i;
        assert(pbps_step(&p,s) == 0);
    }
    pbps_init(&p);
    s.exempt = 1;
    for (i=1; i<=90; ++i) assert(pbps_step(&p,s) == 0);
    /* Only the most recent 50 samples influence the static-state test. */
    pbps_init(&p);
    for (i=1; i<=90; ++i) {
        s.exempt = i <= 40;
        assert(pbps_step(&p,s) == (i == 90 ? PBPS_STATIC : 0));
    }
    /* A progress event at step 250 belongs to the first window. */
    pbps_init(&p);
    s.exempt = 0;
    for (i=1; i<=540; ++i) {
        s.state = i; s.progress = i >= 250;
        assert(pbps_step(&p,s) == (i == 540 ? PBPS_STAGNANT : 0));
    }
    /* All nine completed windows must be evaluated exactly once by step 2250. */
    pbps_init(&p);
    s.progress = 0;
    for (i=1; i<=2250; ++i) {
        s.state = i;
        f = pbps_step(&p,s);
        if (i%90 == 0 && i/250 != (i-90)/250)
            assert(f == (i == 270 ? PBPS_STAGNANT : (PBPS_STAGNANT | PBPS_RESET)));
        else assert(f == 0);
    }
    puts("PBPS 90-step cadence and 250-step windows passed");
    return 0;
}
