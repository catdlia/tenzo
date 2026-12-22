"""VM-side watchdog: a detached child sleeps WATCHDOG_S seconds and then calls google.colab.runtime.unassign().
Prints the child's own log after 3 s, so that a child that died at once is seen (the first version, used until
22 Dec 17:31, died on a format string and never guarded anything).

Tested 22 Dec 18:11 on a CPU session: 30 s after arming the machine was unassigned. The child then logs
FAILED AttributeError (no notebook to notify): harmless, it is raised after the backend has answered 200.

    colab exec -s <session> --timeout 60 --env WATCHDOG_S=23400 -f vm_watchdog.py
"""
import os
import pathlib
import subprocess
import sys
import time

CHILD = '''
import os, sys, time
log = "/content/vm_watchdog.log"
def say(x):
    with open(log, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + x + chr(10))
from google.colab import runtime
s = int(sys.argv[1])
say(f"armed for {s} s, pid {os.getpid()}, unassign is {callable(runtime.unassign)}")
time.sleep(s)
try:
    say("calling unassign")
    runtime.unassign()
except Exception as e:
    say(f"FAILED {e!r}")
'''
s = str(int(os.environ["WATCHDOG_S"]))
p = subprocess.Popen([sys.executable, "-c", CHILD, s], start_new_session=True,
                     stdout=open("/content/vm_watchdog.err", "w"), stderr=subprocess.STDOUT)
time.sleep(4)
log = pathlib.Path("/content/vm_watchdog.log")
print(log.read_text() if log.exists() else "NO LOG", open("/content/vm_watchdog.err").read()[-500:])
print("WATCHDOG", "OK" if p.poll() is None and log.exists() else "DEAD")
