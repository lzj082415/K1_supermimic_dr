"""Bounded Ctrl+C audit of THIS entry point only; never signals other training jobs."""
from pathlib import Path
import argparse
import json
import os
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    entry = Path(__file__).resolve().parents[1]/'train.py'
    with open(output.with_suffix('.log'), 'w') as log:
        process = subprocess.Popen([sys.executable, str(entry), '--smoke', '--iterations', '100',
                                    '--headless', '--output', str(output)],
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        sent = False
        started = time.monotonic()
        try:
            while process.poll() is None and time.monotonic()-started < 180:
                status_file = output/'status.json'
                status = json.loads(status_file.read_text()) if status_file.exists() else {}
                if status.get('updates', 0) >= 1 and not sent:
                    os.killpg(process.pid, signal.SIGINT)
                    sent = True
                time.sleep(.5)
            if process.poll() is None:
                raise TimeoutError('Ctrl+C audit exceeded 180 seconds')
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
    status = json.loads((output/'status.json').read_text())
    report = dict(sigint_sent=sent, process_return_code=process.returncode,
                  state=status['state'], checkpoint_exists=(output/'model_interrupt.pt').is_file())
    (output/'interrupt_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not (sent and process.returncode == 130 and status['state'] == 'stopped_by_user' and report['checkpoint_exists']):
        raise RuntimeError(f'Ctrl+C audit failed: {report}')


if __name__ == '__main__':
    main()
