"""壤积低精度推理领域库。"""

from .matrix import Matrix
from .layer_spec import Layer
from .qparams import QParams
from .matmul_int import matmul_int
from .quantize import quantize
from .calibrate import calibrate
from .execution import run_int8, run_float
from .conformance import conformance
from .audit import audit
from .release_gate import (
    BatchRowConsistency,
    HoldoutValidation,
    ReleaseReport,
    ReleasePolicy,
    ReplaySample,
    TraceVerdict,
    check_batch_row_consistency,
    assert_batch_row_consistency,
    batch_row_consistency,
    check_graph_topology,
    classify_score,
    evaluate_cohort,
    evaluate_holdout,
    make_release_policy,
    replay_one,
    replay_release,
    replay_traces,
    resolve_graph_map,
    validate_holdout,
)
from .regime_calibration import (
    CONFIG_PER_REGIME,
    CONFIG_SHARED,
    COMBINE_BALANCED,
    COMBINE_COVER,
    DUPLICATION_TOLERANCE,
    DuplicationInvariance,
    RegimeCohort,
    RegimeCalibration,
    check_duplication_invariance,
    verify_duplication_invariance,
    calibrate_regimes,
    calibrate_by_regime,
    calibrate_regime,
    calibrate_per_regime,
    build_graph,
    collect_layer_ranges,
    combine_ranges,
    normalize_cohorts,
    replicate_rows,
)
from .distribution import (
    ColumnDistribution,
    ColumnGap,
    FirstDivergence,
    distribution_gaps,
    first_distribution_divergence,
    locate_distribution_divergence,
    locate_input_divergence,
    distribution_first_gap,
    locate_first_divergence,
    first_gap_location,
)
from .pump_release import (
    ReleaseBlocked,
    release_entry,
    release_entrypoint,
    run_release,
    publish_release,
    run_regime_release,
    regime_release_entry,
)

__all__ = [
    'Matrix', 'Layer', 'QParams', 'matmul_int', 'quantize', 'calibrate',
    'run_int8', 'run_float', 'conformance', 'audit',
    # 回放与发布门槛（旧接口保持可用）
    'ReleasePolicy', 'ReplaySample', 'ReleaseReport', 'TraceVerdict',
    'BatchRowConsistency', 'HoldoutValidation', 'ReleaseBlocked',
    'replay_release', 'replay_traces', 'replay_one', 'evaluate_cohort',
    'classify_score', 'check_graph_topology', 'resolve_graph_map',
    'check_batch_row_consistency', 'assert_batch_row_consistency',
    'batch_row_consistency', 'validate_holdout', 'evaluate_holdout',
    # 按工况校准
    'RegimeCohort', 'RegimeCalibration', 'calibrate_regimes',
    'calibrate_by_regime', 'calibrate_regime', 'calibrate_per_regime',
    'normalize_cohorts', 'replicate_rows', 'collect_layer_ranges',
    'combine_ranges', 'build_graph', 'check_duplication_invariance',
    'verify_duplication_invariance',
    'DuplicationInvariance', 'COMBINE_COVER', 'COMBINE_BALANCED',
    'CONFIG_PER_REGIME', 'CONFIG_SHARED', 'DUPLICATION_TOLERANCE',
    # 分布差异定位
    'FirstDivergence', 'ColumnGap', 'ColumnDistribution',
    'distribution_gaps', 'first_distribution_divergence',
    'locate_distribution_divergence', 'locate_input_divergence',
    'distribution_first_gap', 'locate_first_divergence', 'first_gap_location',
    # 发布入口
    'release_entry', 'release_entrypoint', 'run_release', 'publish_release',
    'run_regime_release', 'regime_release_entry', 'make_release_policy',
]
