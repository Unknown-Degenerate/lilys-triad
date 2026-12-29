/* Exact equivalent of glyph_reader.cell_masks on a packed BGR logical grid.
 * Sum of the middle pair preserves half-integer medians until thresholding. */
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>

void ml_cells(const uint8_t *pixels, size_t rows, size_t cols, int threshold,
              uint8_t *mask, uint8_t *fg, uint8_t *bg) {
    const size_t stride = cols * 10 * 3;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            const uint8_t *cell = pixels + r * 12 * stride + c * 30;
            const size_t i = r * cols + c;
            int m[3], sum[3] = {0}, count = 0;
            for (int k = 0; k < 3; ++k) {
                int a = cell[k], b = cell[27+k];
                int d = cell[11*stride+k], e = cell[11*stride+27+k];
                int lo = a < b ? a : b, hi = a > b ? a : b;
                if (d < lo) lo = d;
                if (e < lo) lo = e;
                if (d > hi) hi = d;
                if (e > hi) hi = e;
                m[k] = a + b + d + e - lo - hi;
                bg[3*i+k] = (uint8_t)(m[k] / 2);
            }
            for (int y = 0; y < 12; ++y) {
                for (int x = 0; x < 10; ++x) {
                    const uint8_t *p = cell + y * stride + x * 3;
                    int hit = (abs(2*p[0]-m[0]) > 2*threshold) |
                              (abs(2*p[1]-m[1]) > 2*threshold) |
                              (abs(2*p[2]-m[2]) > 2*threshold);
                    mask[i*120 + y*10 + x] = (uint8_t)hit;
                    count += hit;
                    for (int k = 0; k < 3; ++k) sum[k] += hit * p[k];
                }
            }
            for (int k = 0; k < 3; ++k)
                fg[3*i+k] = count ? (uint8_t)(sum[k] / count) : 0;
        }
    }
}
