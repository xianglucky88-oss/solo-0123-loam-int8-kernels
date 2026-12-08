import json
import sys
from loam_int8_kernels import Matrix, Layer, QParams, audit, calibrate, conformance, matmul_int, quantize, run_int8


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


def run(case):
    if case == 'conformance':
        return check_limits()
    layers, calibration, probes = inputs()
    quantized = calibrate(layers, calibration)
    if case == 'infer':
        return {key: grid.rows for key, grid in run_int8(quantized, probes, tile=2).items()}
    if case == 'audit':
        return audit(layers, quantized, probes, tile=2)
    raise ValueError(f'未知演示 {case}')


if __name__ == '__main__':
    print(json.dumps(run(sys.argv[1]), ensure_ascii=False, indent=2))
