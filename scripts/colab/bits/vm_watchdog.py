"""VM-side watchdog (uploaded by boot.sh): spawn a detached child that sleeps WATCHDOG_S seconds and then calls
google.colab.runtime.unassign(), logging the outcome to /content/vm_watchdog.log. The child survives this exec call
(start_new_session, as the job's background() does). Run via:

    colab exec -s c5b --timeout 60 --env WATCHDOG_S=23400 -f vm_watchdog.py

The laptop-side systemd timer (colab-watchdog) is the primary net; this one covers a dead laptop session.
"""
import os
import subprocess
import sys
import textwrap

delay = os.environ.get("WATCHDOG_S", "23400")
code = textwrap.dedent(f"""
    import time, pathlib
    p = pathlib.Path("/content/vm_watchdog.log")
    p.write_text("armed %s for {delay}s (pid %%d)\\n" %% (time.strftime("%H:%M:%S"), __import__("os").getpid()))
    time.sleep({delay})
    try:
        from google.colab import runtime
        runtime.unassign()
        with p.open("a") as f: f.write("unassign called %s\\n" %% time.strftime("%H:%M:%S"))
    except Exception as e:
        with p.open("a") as f: f.write("unassign FAILED %s: %%r\\n" %% (time.strftime("%H:%M:%S"), e))
""")
subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
print("vm watchdog armed for", delay, "s; detached child spawned")
