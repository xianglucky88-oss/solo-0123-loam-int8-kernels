import json
import os
import sys
from loam_int8_kernels import Matrix, Layer, QParams, audit, calibrate, conformance, matmul_int, quantize, run_int8
from dataclasses import asdict
from loam_int8_kernels import ReleasePolicy, ReplaySample, replay_release


def parse_cli(argv):
    """Parse ``case [--backend python|c|auto]``.

    The backend defaults to ``LOAM_BACKEND`` or ``python`` so the original
    offline workflows keep their exact behaviour without extra flags.
    """
    backend = os.environ.get('LOAM_BACKEND', 'python')
    case = None
    args = list(argv[1:])
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith('--backend='):
            backend = arg.split('=', 1)[1]
        elif arg == '--backend':
            i += 1
            if i >= len(args):
                raise ValueError('--backend 需要一个参数：python、c 或 auto')
            backend = args[i]
        elif arg.startswith('--'):
            raise ValueError(f'未知选项 {arg}')
        elif case is None:
            case = arg
        else:
            raise ValueError(f'多余的位置参数 {arg}')
        i += 1
    if case is None:
        raise ValueError('缺少演示用例：infer、audit、conformance 或 release')
    if backend not in ('python', 'c', 'auto'):
        raise ValueError(f'未知后端 {backend!r}，可选 python、c、auto')
    return case, backend


def inputs():
    representation = Matrix(((-2, 4, 1), (1, -2, 5), (.7, 0, -3), (2, 3, 1)))
    probes = Matrix(((.3, 2, 3), (-1, 1, -2), (5, -2, 1)))
    layers = (Layer('mix', Matrix(((.6, -.2), (.3, .9), (-.8, .2))), (.1, .3), 'relu'),
              Layer('readout', Matrix(((.6,), (-.7,))), (.2,)))
    return layers, representation, probes


def check_limits():
    left_params, right_params = (QParams(.05, -14),), (QParams(.07, 10),)
    a = quantize(Matrix(((1, 0, -2, 3, 0), (0, 1, 2, 1, -1))), left_params)
    b = quantize(Matrix(((2, 1), (.25, 2), (-1, 1), (1, .2), (.5, -1))), right_params)
    report = conformance(a, b, tile=3)
    count = 33026
    unit = (QParams(1, -128),)
    extreme_left = quantize(Matrix(((255,) * count,)), unit)
    extreme_right = quantize(Matrix(((255,),) * count), unit)
    try:
        matmul_int(extreme_left, extreme_right)
    except OverflowError:
        report['overflow_detected'] = True
    else:
        report['overflow_detected'] = False
    return report


def release_demo(backend='python'):
    layers = (Layer('features', Matrix(((1.0, 0.0), (0.0, 0.5))), (0.0, 0.0), 'relu'),
              Layer('trip_score', Matrix(((1.0,), (0.2,))), (0.0,)))
    calibration = Matrix(((0.0, 0.0), (0.4, 0.4), (1.0, 1.0), (0.6, 0.2)))
    quantized = calibrate(layers, calibration)
    probes = (ReplaySample('pump-normal-01', 'steady', (0.25, 0.3)),
              ReplaySample('pump-normal-02', 'steady', (0.7, 0.2)),
              ReplaySample('pump-normal-03', 'steady', (0.5, 0.0)),
              ReplaySample('pump-start-01', 'startup', (1.7, 1.5)),
              ReplaySample('pump-start-02', 'startup', (1.2, 0.25)))
    gate = ReleasePolicy(trip_at=0.5, float_guard=0.02, max_score_error=0.03,
                         max_clipped_share=0.1, minimum_cases=2)
    return asdict(replay_release(layers, quantized, probes, {'steady': gate, 'startup': gate},
                                tile=2, backend=backend))


def run(case, backend='python'):
    if case == 'release':
        return release_demo(backend)
    if case == 'conformance':
        return check_limits()
    layers, calibration, probes = inputs()
    quantized = calibrate(layers, calibration)
    if case == 'infer':
        return {key: grid.rows for key, grid in run_int8(quantized, probes, tile=2, backend=backend).items()}
    if case == 'audit':
        return audit(layers, quantized, probes, tile=2, backend=backend)
    raise ValueError(f'未知演示 {case}')


if __name__ == '__main__':
    case, backend = parse_cli(sys.argv)
    print(json.dumps(run(case, backend), ensure_ascii=False, indent=2))
