#!/bin/bash
set -eu
umask 077
base="$HOME/.afm-shortcuts"
folder="${1:-$HOME/Downloads/AFM_cell_analyzer-performance-optimization}"
launcher=Start_AFM_GitHub_Worker.command
if [ ! -f "$folder/$launcher" ]; then
  printf 'Drag the folder containing %s into Terminal and press Return.\n' "$launcher"
  IFS= read -r folder
  folder="${folder% }"
  folder="${folder//\\ / }"
  if [ ! -f "$folder/$launcher" ]; then echo 'Launcher missing. No changes made.'; exit 1; fi
fi
python3 -c 'import sys;assert sys.version_info >= (3,8)' || exit 1
mkdir -p "$base"
chmod 700 "$base"
(cd "$folder" && pwd -P) > "$base/folder"
cat > "$base/control.py" <<'PY'
from pathlib import Path
import fcntl,os,signal,subprocess,sys,time

base=Path(__file__).resolve().parent
log=base/'worker.log'
stop=base/'stop'
root=Path((base/'folder').read_text().strip())
launcher='Start_AFM_GitHub_Worker.command'
cmd=sys.argv[1] if len(sys.argv)>1 else 'help'
def acquire():
    f=open(base/'lock','a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f

def serve():
    guard=acquire()
    if not guard:return
    stop.unlink(missing_ok=True)
    print(time.ctime(),'Starting AFM',flush=True)
    proc=subprocess.Popen(['/bin/bash',launcher],cwd=root,start_new_session=True,
                          env=dict(os.environ,AFM_WORKER_MODE='turbo'))
    while proc.poll() is None:
        if stop.exists():
            try:os.killpg(proc.pid,signal.SIGINT)
            except ProcessLookupError:pass
            proc.wait()
            break
        time.sleep(.25)
    print(time.ctime(),'Launcher exited',proc.returncode,flush=True)

if cmd=='_serve':
    serve()
elif cmd=='live':
    log.touch(exist_ok=True)
    try:subprocess.run(['tail','-n','15','-F',str(log)])
    except KeyboardInterrupt:print('Live view closed. Worker unchanged.')
elif cmd=='log':
    subprocess.run(['tail','-n','40',str(log)]) if log.exists() else print('No log yet.')
elif cmd in ('start','run','stop','status'):
    guard=acquire()
    if guard is None:
        if cmd=='stop':
            stop.touch()
            for i in range(40):
                time.sleep(.25)
                if acquire() is not None:
                    print('AFM launcher stopped.')
                    break
            else:print('Stop requested. Check afm status and afm log.')
        else:print('AFM launcher active. Type afm live to follow progress. Check Mac worker in Streamlit for readiness.')
    elif cmd in ('start','run'):
        if not (root/launcher).is_file():sys.exit('Launcher moved. Run the installer again.')
        guard.close()
        if log.exists() and log.stat().st_size>5_000_000:log.replace(base/'previous.log')
        with log.open('ab') as out:
            p=subprocess.Popen([sys.executable,__file__,'_serve'],stdin=subprocess.DEVNULL,
                               stdout=out,stderr=out,start_new_session=True)
        time.sleep(1)
        if p.poll() is not None:sys.exit('Launcher exited. Type afm log for details.')
        print('Starting AFM in Turbo mode. Type afm live to follow progress. Check Mac worker in Streamlit for readiness.')
    else:print('No AFM launcher started by this shortcut is running.')
else:print('Use afm start, afm stop, afm status, afm live or afm log.')
PY
rc="${ZDOTDIR:-$HOME}/.zshrc"
line='afm() { python3 "$HOME/.afm-shortcuts/control.py" "$@"; }'
if ! grep -Fqx "$line" "$rc" 2>/dev/null; then
  printf '\n# AFM Mac worker shortcut\n%s\n' "$line" >> "$rc"
fi
printf 'Installed. Open a new Terminal window and type afm start.\n'
