"""Wait for the supervised serial collector to exit. Never start a second game."""
from pathlib import Path
import sys
from datetime import datetime
import psutil
from pack_close import build


def finish(pid):
    try:
        runner=psutil.Process(pid)
        command=runner.cmdline()
        if not ('run_map_test.py' in command and 'close_collect01' in command):
            raise RuntimeError('Unexpected process')
        print(datetime.now(),'Waiting for collection exit',flush=True)
        runner.wait()
    except psutil.NoSuchProcess:
        pass
    status=Path(__file__).resolve().parents[2]/'logs/close_collect01.status.log'
    last=status.read_text().splitlines()[-1]
    if 'EXIT=0' not in last:
        raise RuntimeError('Incomplete serial run, preserving partial files: '+last)
    build()
    print(datetime.now(),'Export complete',flush=True)


if __name__=='__main__':finish(int(sys.argv[1]))
