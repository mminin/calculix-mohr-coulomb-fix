#!/usr/bin/env python3
"""Build an isolated read-only probe before the first relaxation pseudo-step.

The selected capture intentionally exits 86. correction.bin contains a copy of
the RHS, not a computed Newton correction. Do not use it as a correction audit.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import newton_snapshot as snapshot

original = snapshot.instrument


def instrument(text, mode='load'):
    text = original(text, mode)
    anchor = '              if(relax.mass==NULL) relax_masses(&relax,ad,au,jq,irow,nzs[0],nasym);'
    capture = '''              if(relax.mass==NULL){
                MDDim md={*istep,iinc,iit,icutb,*nk,*ne,*nkon,mt,mi[0],*nstate_,
                  *nmat,*ncmat_,*ntmat_,*npmat_,mi[2],neq[0],nzs[0],nzs[1],nzs[2],*iprestr,nasym,time,theta,dtheta};
                md_before(&md,ad,au,jq,irow,b,co,kon,ipkon,lakon,nactdof,
                  ielmat,elcon,nelcon,plicon,nplicon,prestr,xstateini,xstate,sti,xstiff,vold);
                relax_masses(&relax,ad,au,jq,irow,nzs[0],nasym);
                if(md_active) md_write("relax_mass.bin",relax.mass,relax.n,sizeof(double));
                md_after(b);
              }'''
    if text.count(anchor) == 1:
        return text.replace(anchor, capture)
    anchor = '                relax_enlarge_masses(&relax,ad,au,jq,irow,nzs[0],nasym);'
    if text.count(anchor) != 1:
        raise ValueError('unexpected relaxation mass initialization hook')
    # The corrected policy has already assembled and merged both bounds.
    body = capture.removeprefix('              if(relax.mass==NULL){\n').removesuffix('\n              }')
    body = body.replace('                relax_masses(&relax,ad,au,jq,irow,nzs[0],nasym);\n', '')
    return text.replace(anchor, anchor+'\n'+body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--spooles', type=Path, required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--increment', type=int, default=1)
    parser.add_argument('--libraries', default='-larpack -llapack -lblas')
    args = parser.parse_args()
    args.mode, args.attempt, args.first, args.last = 'load', 1, 1, 1
    args.continue_after_capture = False
    snapshot.instrument = instrument
    report = snapshot.build(args)
    report['scope'] = __doc__
    (args.output/'build.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
