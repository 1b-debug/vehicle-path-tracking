"""Isolate path curvature, speed and steering delay in the bicycle simulation."""

from argparse import ArgumentParser
from collections import deque
import csv
import json
from math import atan, degrees, tan
from pathlib import Path as FilePath

import numpy as np

from control import Path, Vehicle, clip_steering
from simulate import COLORS, CONTROLLERS, DT, STEER_LIMIT, WHEELBASE, plt, write_replay


class SteeringDelay:
    def __init__(self, seconds):
        samples = round(seconds / DT)
        if seconds < 0 or not np.isclose(samples * DT, seconds):
            raise ValueError('Delay must be a nonnegative multiple of the simulation step')
        self.pending = deque([0.0] * samples)

    def step(self, command):
        self.pending.append(clip_steering(command, STEER_LIMIT))
        return self.pending.popleft()


def run(path, controller, speed, amplitude, frequency, offset, delay, steps):
    car = Vehicle(0, offset, atan(amplitude * frequency))
    actuator = SteeringDelay(delay)
    rows = []
    for index in range(steps):
        rear = np.array([car.x, car.y])
        nearest, along, heading = path.project(rear)
        signed = np.dot(rear - nearest, [-np.sin(heading), np.cos(heading)])
        error = np.copysign(np.linalg.norm(rear - nearest), signed)
        requested = controller(car, path, speed, WHEELBASE)
        applied = actuator.step(requested)
        rows.append((index * DT, car.x, car.y, error, degrees(applied), along,
                     float(abs(applied) == STEER_LIMIT), degrees(requested)))
        car = car.step(applied, speed, WHEELBASE, DT)
    return np.asarray(rows)


def reversals(steering, threshold):
    """Count direction changes once steering moves threshold degrees past a local extreme."""
    turning, direction, count = steering[0], 0, 0
    for angle in steering[1:]:
        change = angle - turning
        if direction == 0:
            if abs(change) >= threshold:
                direction = 1 if change > 0 else -1
                turning = angle
        elif direction * change >= 0:
            turning = angle
        elif direction * change <= -threshold:
            count += 1
            direction *= -1
            turning = angle
    return count


def forward_samples(history, grid):
    progress = history[:, 5]
    first_crossing = np.r_[True, progress[1:] > np.maximum.accumulate(progress[:-1])]
    forward = history[first_crossing]
    if not (forward[0, 5] <= grid[0] < grid[-1] <= forward[-1, 5]):
        raise RuntimeError(f'Trajectory did not cover the evaluation section: {forward[-1, 5]:.2f} m')
    return forward


def measure(history, grid, excursion):
    """Sample the first forward traversal of each reference-path station."""
    progress = history[:, 5]
    forward = forward_samples(history, grid)
    arclength = forward[:, 5]
    error = np.interp(grid, arclength, forward[:, 3])
    steer = np.interp(grid, arclength, forward[:, 4])
    saturation = np.interp(grid, arclength, forward[:, 6])
    start, end = np.interp(grid[[0, -1]], arclength, forward[:, 0])
    times = history[:, 0]
    interior = history[(times > start) & (times < end)]
    steer_time = np.r_[start, interior[:, 0], end]
    steer_samples = np.r_[np.interp(start, times, history[:, 4]), interior[:, 4],
                          np.interp(end, times, history[:, 4])]
    changes = np.abs(np.diff(steer_samples))
    return {
        'rmse_m': float(np.sqrt(np.mean(error**2))),
        'absolute_error_p95_m': float(np.percentile(np.abs(error), 95)),
        'steer_variation_deg': float(changes.sum()),
        'steer_rate_p95_deg_s': float(np.percentile(changes / np.diff(steer_time), 95)),
        'steer_saturation_fraction': float(saturation.mean()),
        'steering_reversals': reversals(steer_samples, excursion),
        'entry_time_s': float(start), 'exit_time_s': float(end),
        'backward_progress_steps': int(np.count_nonzero(np.diff(progress) < -1e-6)),
    }, error, steer


def charts(output, scenarios, sampled, grid, delay_names):
    main_names = list(scenarios)[:4]
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6), sharex=True, sharey=True, layout='constrained')
    for axis, key in zip(axes.flat, main_names):
        x = scenarios[key]
        axis.set(title=f"{x['speed_m_s']:g} m/s · {x['curvature']} curvature", xlabel='Reference arc length (m)',
                 ylabel='Rear-axle error (m)')
        for name, (error, _) in sampled[key].items():
            axis.plot(grid, error, color=COLORS[name], label=name)
        axis.axhline(0, color='#919da4', linewidth=0.8)
        axis.grid(alpha=0.20)
    axes[0, 0].legend(loc='lower right')
    fig.savefig(output / 'matrix.svg', metadata={'Date': None})
    plt.close(fig)

    fig, axes = plt.subplots(len(delay_names), 2, figsize=(10, 7.5), sharex=True, layout='constrained')
    for (left, right), key in zip(axes, delay_names):
        delay = scenarios[key]['steering_delay_s']
        left.set(title=f'{delay:g} s delay · lateral error', ylabel='Error (m)')
        right.set(title=f'{delay:g} s delay · applied steering', ylabel='Steer (deg)', ylim=(-32, 32))
        for method, (error, steer) in sampled[key].items():
            left.plot(grid, error, color=COLORS[method], label=method)
            right.plot(grid, steer, color=COLORS[method], label=method)
        for value in (-degrees(STEER_LIMIT), degrees(STEER_LIMIT)):
            right.axhline(value, color='#919da4', linestyle=':', linewidth=0.8)
        for axis in (left, right):
            axis.grid(alpha=0.20)
    axes[0, 0].legend(loc='lower right')
    for axis in axes[-1]:
        axis.set_xlabel('Reference arc length (m)')
    fig.savefig(output / 'delay.svg', metadata={'Date': None})
    plt.close(fig)


def build_matrix(config):
    start, end = config['evaluation_arc_m']
    grid = np.linspace(start, end, round((end - start) / config['spatial_step_m']) + 1)
    radius_limit = WHEELBASE / tan(STEER_LIMIT)
    scenarios, replay, labels, curves = {}, {}, {}, {}

    def add_case(speed_name, curvature_name, delay):
        key = f'{speed_name}-speed-{curvature_name}-curvature-{round(delay * 1000)}ms'
        if key in scenarios:
            return key
        speed = config['speeds_m_s'][speed_name]
        geometry = config['paths'][curvature_name]
        amplitude, frequency = geometry['amplitude_m'], geometry['frequency_rad_per_m']
        x = np.linspace(-3, 240, 2431)
        path = Path(np.column_stack((x, amplitude * np.sin(frequency * x))))
        steps = int(1.5 * (end + 15) / speed / DT) + 1
        tracks = {name: run(path, controller, speed, amplitude, frequency, config['start_offset_m'], delay, steps)
                  for name, controller in CONTROLLERS.items()}
        curvature = 1 / (amplitude * frequency**2)
        peak_stations = (np.arange(-20, 21) + 0.5) * np.pi / frequency
        section_x = path.at(start)[0], path.at(end)[0]
        if not np.any((peak_stations >= section_x[0]) & (peak_stations <= section_x[1])):
            raise RuntimeError('Evaluation section does not include the configured peak reference curvature')
        scores, curves[key] = {}, {}
        for name, track in tracks.items():
            score, error, steer = measure(track, grid, config['oscillation_min_excursion_deg'])
            scores[name], curves[key][name] = score, (error, steer)
        scenarios[key] = {'speed_m_s': speed, 'curvature': curvature_name, 'steering_delay_s': delay,
                          'minimum_reference_radius_m': curvature, 'geometrically_feasible': curvature >= radius_limit,
                          'controllers': scores}
        speed_label, path_label = {'low': '低速', 'high': '高速'}[speed_name], {'low': '缓弯', 'high': '急弯'}[curvature_name]
        labels[key] = f'{speed_label} {speed:g} m/s · {path_label} · 延迟 {delay:g} s'
        replay[key] = path, tracks
        return key

    for speed in ('low', 'high'):
        for curvature in ('low', 'high'):
            add_case(speed, curvature, 0)
    study = config['delay_control']
    delay_names = [add_case(study['speed'], study['curvature'], delay) for delay in study['seconds']]
    report = {'protocol': config, 'dt_s': DT, 'wheelbase_m': WHEELBASE, 'steering_limit_deg': degrees(STEER_LIMIT),
              'minimum_vehicle_radius_m': radius_limit, 'scenarios': scenarios}
    return report, replay, labels, curves, grid, delay_names


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=FilePath, default=FilePath('experiments/matrix.json'))
    parser.add_argument('--output', type=FilePath, default=FilePath('results/matrix'))
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=True)
    report, replay, labels, curves, grid, delay_names = build_matrix(config)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    with (args.output / 'trajectory.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scenario', 'controller', 'time_s', 'x_m', 'y_m', 'error_m', 'steer_deg', 'progress_m',
                         'saturated', 'requested_deg'])
        for key, (_, tracks) in replay.items():
            for method, track in tracks.items():
                writer.writerows((key, method, *row) for row in track.round(6))
    write_replay(replay, args.output / 'replay.html', labels)
    charts(args.output, report['scenarios'], curves, grid, delay_names)
    print(f"Compared {len(report['scenarios'])} cases on {len(grid)} shared reference stations.")


if __name__ == '__main__':
    main()
