import datetime
import json
from pathlib import Path
import re
import subprocess
import sys

root=Path('/home/yuyf/cs539/b14-sequence-pairs-20261201/run')
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
command=sys.argv[1:]
record={'command':command,'started_utc':now()}
(root/'full-process.json').write_text(json.dumps(record,indent=2)+'\n')
process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
with (root/'epoch_timestamps.jsonl').open('x') as events:
    for line in process.stdout:
        stamp=now()
        print(line,end='',flush=True)
        found=re.match(r'^B14 seed (\d+) epoch (\d+)/(\d+):',line)
        if found:
            events.write(json.dumps({'observed_utc':stamp,'seed':int(found[1]),'epoch':int(found[2]),'epochs':int(found[3])})+'\n')
            events.flush()
code=process.wait()
record.update(finished_utc=now(),exit_code=code)
(root/'full-process.json').write_text(json.dumps(record,indent=2)+'\n')
raise SystemExit(code)
