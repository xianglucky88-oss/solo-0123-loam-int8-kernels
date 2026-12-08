"""命令行入口：读取检修单 JSON，输出零位偏移诊断报告。

用法::

    python3 -m loam_diag.cli diagnose cases/xxx.json
    python3 -m loam_diag.cli replay cases/xxx.json --offset 7
"""

import argparse
import json
import sys

from .diagnosis import diagnose
from .schema import load_case


def _json_default(value):
    from fractions import Fraction
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError(f'不可序列化类型 {type(value)}')


def load_document(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def replay(case, offset: int) -> dict:
    result = {}
    for trajectory in case.trajectories:
        values = tuple(nominal + step * offset
                       for nominal, step in zip(trajectory.nominal, case.per_grid, strict=True))
        activations = case.model.run(values)
        result[trajectory.trajectory] = {
            'sensor_values': list(values),
            'layers': {name: list(grid) for name, grid in activations.items()},
        }
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='零位偏移故障诊断')
    sub = parser.add_subparsers(dest='command', required=True)
    diag = sub.add_parser('diagnose', help='输出完整诊断报告')
    diag.add_argument('case_file')
    rep = sub.add_parser('replay', help='按给定整数偏移逐格回放 INT8 推理')
    rep.add_argument('case_file')
    rep.add_argument('--offset', type=int, required=True)
    args = parser.parse_args(argv)

    document = load_document(args.case_file)
    case = load_case(document)
    if args.command == 'replay':
        if case.errors:
            print(json.dumps({'status': 'input_error', 'errors': case.errors},
                             ensure_ascii=False, indent=2))
            return 2
        print(json.dumps(replay(case, args.offset), ensure_ascii=False, indent=2,
                         default=_json_default))
        return 0

    report = diagnose(case)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=_json_default))
    return 2 if report['status'] == 'input_error' else 0


if __name__ == '__main__':
    sys.exit(main())
