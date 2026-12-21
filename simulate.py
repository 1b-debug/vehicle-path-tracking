"""成对运行路径跟踪仿真，生成对比图与网页回放。"""

from argparse import ArgumentParser
import csv
import json
from math import atan, degrees, radians
from pathlib import Path as FilePath

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from control import Path, Vehicle, clip_steering, pure_pursuit, stanley


plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans'],
                     'svg.fonttype': 'none', 'axes.unicode_minus': False})
DT = 0.05
WHEELBASE = 2.7
STEER_LIMIT = radians(27)
SCENARIOS = {
    'nominal': {'amplitude': 2.5, 'frequency': 0.11, 'speed': 5.0, 'duration': 20, 'offset': -1.5},
    'tight_fast': {'amplitude': 5.0, 'frequency': 0.23, 'speed': 10.0, 'duration': 20, 'offset': -1.5},
}
CONTROLLERS = {'Pure Pursuit': pure_pursuit, 'Stanley': stanley}
COLORS = {'Pure Pursuit': '#20679b', 'Stanley': '#b34c33'}


def simulate(path, controller, scenario, steps):
    v = scenario['speed']
    car = Vehicle(0, scenario['offset'], atan(scenario['amplitude'] * scenario['frequency']))
    history = []
    for index in range(steps):
        rear = np.array([car.x, car.y])
        nearest, along, heading = path.project(rear)
        error = np.dot(rear - nearest, [-np.sin(heading), np.cos(heading)])
        # Preserve full distance if the projection falls on a path endpoint.
        error = np.copysign(np.linalg.norm(rear - nearest), error)
        command = controller(car, path, v, WHEELBASE)
        applied = clip_steering(command, STEER_LIMIT)
        history.append((index * DT, car.x, car.y, error, degrees(applied), along, abs(command) >= STEER_LIMIT))
        car = car.step(applied, v, WHEELBASE, DT)
    return np.asarray(history)


def metrics(history):
    error = history[:, 3]
    steer = history[:, 4]
    worst = int(np.argmax(np.abs(error)))
    return {
        'mean_abs_error_m': float(np.mean(np.abs(error))),
        'rmse_m': float(np.sqrt(np.mean(error**2))),
        'max_abs_error_m': float(abs(error[worst])),
        'worst_at_s': float(history[worst, 0]),
        'steer_total_variation_deg': float(np.abs(np.diff(steer)).sum()),
        'steer_rate_p95_deg_s': float(np.percentile(np.abs(np.diff(steer)) / DT, 95)),
        'steer_saturation_fraction': float(np.mean(history[:, 6])),
        'last_projection_m': float(history[-1, 5]),
    }


def plot_comparison(runs, file):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.7), layout='constrained')
    for row, (scenario, (path, trajectories)) in enumerate(runs.items()):
        path_axis, error_axis, steer_axis = axes[row]
        end = max(track[:, 1].max() for track in trajectories.values()) + 5
        visible = path.xy[:, 0] <= end
        path_axis.plot(path.xy[visible, 0], path.xy[visible, 1], '--', color='#4c5964', label='参考线')
        for name, history in trajectories.items():
            opts = {'color': COLORS[name], 'label': name}
            path_axis.plot(history[:, 1], history[:, 2], **opts)
            error_axis.plot(history[:, 0], history[:, 3], **opts)
            steer_axis.plot(history[:, 0], history[:, 4], **opts)
        path_axis.set(title={'nominal': '常规弯道轨迹', 'tight_fast': '高速急弯轨迹'}.get(scenario, scenario), xlabel='x (m)', ylabel='y (m)')
        error_axis.set(title='后轴误差', xlabel='时间 (s)', ylabel='有符号误差 (m)')
        steer_axis.set(title='执行转角', xlabel='时间 (s)', ylabel='转角 (°)')
        for limit in (-degrees(STEER_LIMIT), degrees(STEER_LIMIT)):
            steer_axis.axhline(limit, ls=':', color='#78838c', lw=0.8)
        for axis in axes[row]:
            axis.grid(alpha=0.18)
        if row == 0:
            path_axis.legend(fontsize=8)
    fig.savefig(file)
    fig.savefig(file.with_suffix('.png'), dpi=160)
    plt.close(fig)


def replay_data(runs, labels=None, *, speed_column=None):
    data = {}
    columns = [0, 1, 2, 3, 4] + ([] if speed_column is None else [speed_column])
    for name, (path, tracks) in runs.items():
        last_x = max(history[:, 1].max() for history in tracks.values())
        visible = path.xy[:, 0] <= last_x + 5
        data[name] = {
            'label': labels[name] if labels else {'nominal': '常规弯道', 'tight_fast': '高速急弯'}.get(name, name),
            'reference': path.xy[visible][::6].round(2).tolist(),
            'tracks': {key: history[::4, columns].round(3).tolist() for key, history in tracks.items()},
        }
    return data


def write_replay_data(data, output):
    template = FilePath(__file__).with_name('replay_template.html').read_text(encoding='utf-8')
    output.write_text(template.replace('__SIMULATION_DATA__', json.dumps(data, separators=(',', ':'))), encoding='utf-8')


def write_replay(runs, output, labels=None):
    write_replay_data(replay_data(runs, labels), output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=FilePath, default=FilePath('results'))
    parser.add_argument('--steps', type=int, help='快速检查时限制每个场景的采样步数')
    args = parser.parse_args()
    if args.steps is not None and args.steps < 2:
        parser.error('--steps 至少需要 2 个仿真采样点')
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'dt_s': DT, 'wheelbase_m': WHEELBASE, 'steering_limit_deg': degrees(STEER_LIMIT), 'scenarios': {}}
    runs = {}
    for name, scenario in SCENARIOS.items():
        x = np.linspace(-3, 240, 2431)
        path = Path(np.column_stack((x, scenario['amplitude'] * np.sin(scenario['frequency'] * x))))
        steps = int(scenario['duration'] / DT) + 1
        if args.steps is not None:
            steps = min(args.steps, steps)
        trajectories = {
            key: simulate(path, controller, scenario, steps) for key, controller in CONTROLLERS.items()
        }
        runs[name] = path, trajectories
        report['scenarios'][name] = {
            **scenario, 'samples': steps,
            'min_reference_radius_m': 1 / (scenario['amplitude'] * scenario['frequency']**2),
            'controllers': {key: metrics(history) for key, history in trajectories.items()},
        }
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    with (args.output / 'trajectory.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scenario', 'controller', 'time_s', 'x_m', 'y_m', 'error_m', 'steer_deg', 'progress_m', 'saturated'])
        for scenario, (_, trajectories) in runs.items():
            for controller, history in trajectories.items():
                writer.writerows((scenario, controller, *row) for row in history.round(6))
    plot_comparison(runs, args.output / 'comparison.svg')
    write_replay(runs, args.output / 'replay.html')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
