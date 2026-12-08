"""为浮点和整数图提供有名称的逐层输出。"""

from .float_layer import run
from .layout import validated

BACKENDS = ("python", "c", "auto")


def run_float(layers, values):
    result = {}
    for layer in validated(layers):
        values = run(layer, values)
        result[layer.name] = values
    return result


def _run_python_int8(layers, values, tile):
    result = {}
    for layer in layers:
        if layer.name in result:
            raise ValueError('存在同名层')
        values = layer.run(values, tile=tile)
        result[layer.name] = values
    if not result:
        raise ValueError('量化模型无层')
    return result


def run_int8(layers, values, tile=None, backend='python'):
    """Run the quantized graph and return named per-layer ``Matrix`` outputs.

    ``backend`` selects the inference kernel:

    * ``'python'`` (default): the original pure-Python direct/tiled kernels;
    * ``'c'``: the optional Linux C backend (``loam_int8_kernels.cbackend``),
      raising ``RuntimeError`` if the shared library is unavailable;
    * ``'auto'``: use the C backend when it is available and otherwise fall
      back to the pure-Python backend (deployments without a C compiler).

    The C kernel is mathematically equivalent to the direct Python path;
    ``tile`` is accepted for API compatibility but does not change results.
    """
    layers = tuple(layers)
    names = [layer.name for layer in layers]
    if not names:
        raise ValueError('量化模型无层')
    if len(names) != len(set(names)):
        raise ValueError('存在同名层')

    if backend == 'python':
        return _run_python_int8(layers, values, tile)

    if backend in ('c', 'auto'):
        from .cbackend import c_backend_available, run_int8_c

        if backend == 'c' and not c_backend_available():
            raise RuntimeError(
                'C 后端不可用：请先运行 bash build_c_backend.sh 构建 '
                'libloam_cbackend.so（需要 C 编译器），或改用 backend="python"'
            )
        if c_backend_available():
            return run_int8_c(layers, values)
        if backend == 'auto':
            return _run_python_int8(layers, values, tile)
        # backend == 'c' but availability check raced / failed
        raise RuntimeError('C 后端加载失败，请检查构建或改用 backend="python"')

    raise ValueError(f'未知推理后端 {backend!r}，可选后端：python、c、auto')
