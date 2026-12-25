/* Issue 006 preflight: factor once, solve two RHS through CalculiX's API.
 * Build against the DEFAULT (32-bit ITG) solver object and SPOOLES archive:
 * gcc -O2 -DARCH=Linux -DSPOOLES -I <ccx/src> -I <SPOOLES.2.2> verify/spooles_reuse.c \
 *     <ccx/src/spooles.o> <SPOOLES.2.2/spooles.a> -lpthread -lm -o probe
 * Run in a generated directory: SPOOLES creates spooles.out.
 */
#include <math.h>
#include <stdio.h>
#include "CalculiX.h"
#include "spooles.h"

int main(void) {
    const double cases[2][3] = {{4., 3., 1.}, {1., 1., 2.}};
    int c, rhs;
    for (c = 0; c < 2; ++c) {
        double ad[2] = {cases[c][0], cases[c][1]}, au[1] = {cases[c][2]};
        double zero[2] = {0., 0.}, sigma = 0.;
        ITG icol[2] = {1, 0}, irow[1] = {2}, neq = 2, nzs = 1, symmetry = 0, format = 0;
        spooles_factor(ad, au, zero, zero, &sigma, icol, irow, &neq, &nzs, &symmetry, &format, &nzs);
        for (rhs = 0; rhs < 2; ++rhs) {
            double b[2] = {rhs == 0 ? 1. : 0., rhs == 1 ? 1. : 0.};
            double expected[2] = {b[0], b[1]};
            spooles_solve(b, &neq);
            if (!isfinite(b[0]) || !isfinite(b[1]) ||
                fabs(cases[c][0] * b[0] + cases[c][2] * b[1] - expected[0]) > 1e-12 ||
                fabs(cases[c][2] * b[0] + cases[c][1] * b[1] - expected[1]) > 1e-12) {
                spooles_cleanup();
                fprintf(stderr, "factor reuse failed: matrix %d, RHS %d\n", c, rhs);
                return 1;
            }
        }
        spooles_cleanup();
    }
    puts("PASS: two RHS share one factorisation for positive-definite and indefinite matrices");
    return 0;
}
