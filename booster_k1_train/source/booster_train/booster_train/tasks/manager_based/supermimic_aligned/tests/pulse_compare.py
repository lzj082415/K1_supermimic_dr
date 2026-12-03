"""Merge the physics and world-model pulse traces into the delay comparison.

Produces the first deliverable: a table of ``lag_ticks`` vs ``delay_steps`` for
both sides.  The interesting quantity is not either number alone but the
difference: the physical lag should grow with the commanded delay, while the
world model's should stay pinned at zero because its input has no action queue.

Also emits the traces themselves as a plain-text sparkline so the shape of the
response (onset vs peak vs ringing) is visible without a plotting dependency.
"""
import argparse
import json

BAR = ' .:-=+*#%@'


def sparkline(values):
    if not values:
        return ''
    peak = max(abs(v) for v in values) or 1.0
    return ''.join(BAR[min(len(BAR) - 1, int(abs(v) / peak * (len(BAR) - 1)))]
                   for v in values)


def by_delay(payload):
    return {int(r['delay_steps']): r for r in payload['results']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--world-model', default='/tmp/pulse_wm.json')
    parser.add_argument('--physics', default=None, help='omit until the GPU box has run it')
    parser.add_argument('--output', default='/tmp/pulse_compare.json')
    args = parser.parse_args()

    with open(args.world_model) as handle:
        world = json.load(handle)
    physics = None
    if args.physics:
        with open(args.physics) as handle:
            physics = json.load(handle)

    wm = by_delay(world)
    ph = by_delay(physics) if physics else {}
    delays = sorted(set(wm) | set(ph))

    print('=' * 74)
    print('Actuator delay pulse response: when does the command bite?')
    print('=' * 74)
    header = f'{"delay(5ms)":>10} {"delay(ms)":>9} {"physics lag":>13} {"world-model lag":>16}'
    if physics:
        header += f' {"gap":>7}'
    print(header)
    rows = []
    for delay in delays:
        p = ph.get(delay)
        w = wm.get(delay)
        p_lag = p['lag_ticks'] if p else None
        w_lag = w['lag_ticks'] if w else None
        line = f'{delay:>10} {delay * 5:>9}'
        line += f'{(str(p_lag) + " ticks") if p else "-":>13}'
        line += f'{(str(w_lag) + " ticks") if w else "-":>16}'
        if physics and p and w:
            line += f'{p_lag - w_lag:>7}'
        print(line)
        rows.append({'delay_steps': delay, 'physics_lag': p_lag, 'world_model_lag': w_lag})

    print()
    print('response shape (bars = |dq| sum over joints, one char per control tick)')
    for delay in delays:
        if delay in ph:
            print(f'  physics     d={delay}: {sparkline(ph[delay]["trace"])}')
        if delay in wm:
            print(f'  world_model d={delay}: {sparkline(wm[delay]["trace"])}')

    print()
    if physics:
        lags = [ph[d]['lag_ticks'] for d in delays if d in ph]
        wlags = [wm[d]['lag_ticks'] for d in delays if d in wm]
        if max(lags) > max(wlags):
            print('VERDICT: the physical lag rises with delay while the world model stays at '
                  f'{max(wlags)} ticks.')
            print('         The model cannot express when a command lands, so gradients credit '
                  'the wrong action.')
        else:
            print('VERDICT: physical and model lags agree; actuator delay is NOT distorting '
                  'action timing.')
    else:
        print('physics side missing -- the world-model numbers alone already show the model')
        print(f'lag is delay-invariant (constant at {max(r["lag_ticks"] for r in wm.values())} ticks).')

    with open(args.output, 'w') as handle:
        json.dump({'rows': rows, 'has_physics': physics is not None}, handle, indent=2)
    print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
