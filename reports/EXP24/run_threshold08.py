"""Use the original runner with only the threshold changed."""
import sys
import runner

runner.SPECS['C7']=(32,None,.80)
if __name__=='__main__':
    # C7 is deliberately separate from any six-arm experiment.
    if '--config' not in sys.argv or sys.argv[sys.argv.index('--config')+1]!='C7':
        raise SystemExit('This entry is reserved for C7, threshold 0.80.')
    runner.main()
