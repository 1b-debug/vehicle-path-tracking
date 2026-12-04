"""Compare constant and curvature-planned speed with the same lateral controller."""

from argparse import ArgumentParser
import csv
import json
from math import atan, ceil, degrees, sqrt, tan
from pathlib import Path as FilePath

import numpy as np

from control import Path, Vehicle, pure_pursuit
from run_matrix import SteeringDelay, build_matrix, forward_samples, measure
from simulate import DT, STEER_LIMIT, WHEELBASE, plt, replay_data, write_replay_data
from speed_plan import advance_speed, plan_speed, sine_curvature


METHODS = {'Constant speed': False, 'Curvature plan': True}
COLORS = {'Constant speed': '#20679b', 'Curvature plan': '#b34c33'}


def run(path, curvature, speed, config, delay, planned):
    initial = config['constant_and_initial_speed_m_s']
    acceleration = config['acceleration_limit_m_s2']
    deceleration = config['deceleration_limit_m_s2']
    geometry = config['path']
    car = Vehicle(0, config['start_offset_m'], atan(geometry['amplitude_m'] * geometry['frequency_rad_per_m']))
    steering = SteeringDelay(delay)
    squared = speed**2
    actual_speed = initial
    rows = []
    finish = config['evaluation_arc_m'][1] + 8
    steps = ceil(2 * finish / (min(speed.min(), initial) * DT))
    for index in range(steps):
        rear = np.array([car.x, car.y])
        nearest, along, heading = path.project(rear)
        signed = np.dot(rear - nearest, [-np.sin(heading), np.cos(heading)])
        error = np.copysign(np.linalg.norm(rear - nearest), signed)
        requested = pure_pursuit(car, path, actual_speed, WHEELBASE)
        applied = steering.step(requested)
        kappa = np.interp(along, path.arc, curvature)
        target = sqrt(np.interp(along + DT * actual_speed, path.arc, squared)) if planned else initial
        rows.append((index * DT, car.x, car.y, error, degrees(applied), along, float(abs(applied) == STEER_LIMIT),
                     degrees(requested), actual_speed, target, kappa))
        if along >= finish:
            break
        car = car.step(applied, actual_speed, WHEELBASE, DT)
        actual_speed = advance_speed(actual_speed, target, acceleration, deceleration, DT)
    return np.asarray(rows)


def plot(output, cases, grid, limit, cap, curvature):
    fig, axes = plt.subplots(len(cases), 4, figsize=(12.5, 8.0), sharex=True, squeeze=False, layout='constrained')
    for (delay, series), row in zip(cases.items(), axes):
        for label, y in zip(('Speed (m/s)', 'Curvature (1/m)', 'Applied steer (deg)', 'Rear-axle error (m)'), row):
            y.set_ylabel(label)
            y.grid(alpha=0.2)
        row[0].set_title(f'{delay:g} s steering delay', loc='left')
        row[0].plot(grid, cap, ':', color='#65747d', label='Curvature speed cap')
        row[1].plot(grid, curvature, color='#65747d')
        for value in (-limit, limit):
            row[2].axhline(value, ls=':', color='#65747d', lw=0.8)
        for method, (velocity, steering, error) in series.items():
            for axis, values in zip((row[0], row[2], row[3]), (velocity, steering, error)):
                axis.plot(grid, values, color=COLORS[method], label=method)
    axes[0, 0].legend(fontsize=7, loc='lower right')
    for axis in axes[-1, :]:
        axis.set_xlabel('Reference arc length (m)')
    fig.savefig(output, metadata={'Date': None})
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=FilePath, default=FilePath('experiments/speed_plan.json'))
    parser.add_argument('--matrix', type=FilePath, default=FilePath('experiments/matrix.json'))
    parser.add_argument('--output', type=FilePath, default=FilePath('results/speed-plan'))
    args = parser.parse_args()
    config = json.loads(args.protocol.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    geometry = config['path']
    amplitude, frequency = geometry['amplitude_m'], geometry['frequency_rad_per_m']
    x = np.linspace(0, 180, 3601)
    path = Path(np.column_stack((x, amplitude * np.sin(frequency * x))))
    curvature = sine_curvature(x, amplitude, frequency)
    radius = 1 / (amplitude * frequency**2)
    vehicle_radius = WHEELBASE / tan(STEER_LIMIT)
    if radius < vehicle_radius:
        raise ValueError('The reference path violates the vehicle steering radius')
    speed, cap = plan_speed(path.arc, curvature, config['speed_limit_m_s'], config['reference_lateral_acceleration_m_s2'],
                            config['acceleration_limit_m_s2'], config['deceleration_limit_m_s2'],
                            config['constant_and_initial_speed_m_s'])
    first, last = config['evaluation_arc_m']
    grid = np.linspace(first, last, round((last - first) / config['spatial_step_m']) + 1)
    scenarios, replay, labels, curves = {}, {}, {}, {}
    for delay in config['steering_delays_s']:
        key = f'speed-plan-{round(delay * 1000)}ms'
        tracks = {name: run(path, curvature, speed, config, delay, planned) for name, planned in METHODS.items()}
        scores, curves[delay] = {}, {}
        for name, rows in tracks.items():
            summary, error, steer = measure(rows, grid, 0.5)
            forward = forward_samples(rows, grid)
            velocity = np.interp(grid, forward[:, 5], forward[:, 8])
            rates = np.diff(rows[:, 8]) / DT
            lateral = velocity**2 * np.abs(np.interp(grid, path.arc, curvature))
            summary.update({'transit_time_s': summary['exit_time_s'] - summary['entry_time_s'],
                            'speed_min_m_s': float(velocity.min()), 'speed_max_m_s': float(velocity.max()),
                            'accel_max_m_s2': float(max(0, rates.max())), 'decel_max_m_s2': float(max(0, -rates.min())),
                            'peak_reference_lateral_demand_m_s2': float(lateral.max()),
                            'reference_lateral_target_exceedance_fraction': float(np.mean(
                                lateral > config['reference_lateral_acceleration_m_s2'] + 1e-6))})
            scores[name], curves[delay][name] = summary, (velocity, steer, error)
        scenarios[key] = {'steering_delay_s': delay, 'modes': scores}
        labels[key] = f'速度规划 · Pure Pursuit · 延迟 {delay:g} s'
        replay[key] = path, tracks

    report = {'protocol': config, 'wheelbase_m': WHEELBASE, 'steer_limit_deg': degrees(STEER_LIMIT), 'dt_s': DT,
              'minimum_reference_radius_m': radius, 'vehicle_minimum_radius_m': vehicle_radius, 'scenarios': scenarios}
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    with (args.output / 'trajectory.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scenario', 'mode', 'time_s', 'x_m', 'y_m', 'error_m', 'steer_deg', 'progress_m',
                         'saturated', 'requested_deg', 'speed_m_s', 'target_m_s', 'curvature_per_m'])
        for key, (_, tracks) in replay.items():
            for mode, rows in tracks.items():
                writer.writerows((key, mode, *row) for row in rows.round(6))
    with (args.output / 'reference_profile.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['arc_m', 'curvature_per_m', 'curvature_speed_cap_m_s', 'planned_speed_m_s'])
        writer.writerows(np.column_stack((path.arc, curvature, cap, speed)).round(8))
    plot(args.output / 'comparison.svg', curves, grid, degrees(STEER_LIMIT), np.interp(grid, path.arc, cap),
         np.interp(grid, path.arc, curvature))
    _, previous, previous_labels, _, _, _ = build_matrix(json.loads(args.matrix.read_bytes()))
    write_replay_data({**replay_data(replay, labels, speed_column=8), **replay_data(previous, previous_labels)},
                      args.output / 'replay.html')
    print(f'Compared {len(scenarios)} steering delay settings across {len(grid)} shared path stations.')


if __name__ == '__main__':
    main()
