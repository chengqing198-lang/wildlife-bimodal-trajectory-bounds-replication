"""Rebuild the tables and graphics from the distributed score files."""
from replication import R, D, tables, frame, check, artwork, t1, t2
from tempfile import TemporaryDirectory
import argparse, os, sys, subprocess
from pathlib import Path
import pandas as pd

def reproduce(out):
    out=out.resolve()
    check(not any(q==out or q in out.parents for q in [D,R/'figures',R/'tables']),'Choose a separate output directory.')
    tables(out)
    for f in [t1,t2]:
        pd.testing.assert_frame_equal(pd.read_csv(out/f),pd.read_csv(R/'tables'/f),rtol=0,atol=1e-12)
    with TemporaryDirectory() as tmp:
        os.environ['MPLCONFIGDIR']=tmp
        import plot_history as h, plot_cadence as c
        h.FIG_DIR=c.FIG_DIR=out
        h.make_fig1()
        c.render()
        h.make_fig3()
    count=0
    for n in (1,2,3):
        name=f'Fig{n}_source_ledger.csv'
        ref=frame('figure_source_ledgers/'+name)
        pd.testing.assert_frame_equal(ref,pd.read_csv(out/name,float_precision='round_trip'),rtol=0,atol=1e-12)
        count+=len(ref)
    # Keep the PDF engine separate from the plotting backend and its native font libraries.
    subprocess.run([sys.executable,'-B','-c',
                    'from replication import artwork, Path; import sys; artwork(Path(sys.argv[1]))',
                    str(out)],cwd=R/'scripts',check=True)
    print(f'REPRODUCTION_PASS | tables=2 | GPU_contrasts=80 | figure_rows={count} | figures=3 | atol=1e-12')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=R/'reproduced')
    reproduce(parser.parse_args().output)

