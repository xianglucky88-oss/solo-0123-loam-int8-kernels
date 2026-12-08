"""按工况泵站发布回放的统一门面模块。

把按工况校准（``regime_calibration``）、回放门槛（``release_gate``）、
分布差异定位（``distribution``）与发布入口（``pump_release``）的常用
入口集中再导出，便于以 ``from loam_int8_kernels.regime_release import ...``
的方式调用。所有实现仍分别位于对应模块，旧的 ``calibrate`` 与
``replay_release`` 接口保持可用。
"""

from .distribution import (
    ColumnDistribution,
    ColumnGap,
    FirstDivergence,
    distribution_gaps,
    first_distribution_divergence,
    locate_distribution_divergence,
    locate_first_divergence,
    locate_input_divergence,
)
from .pump_release import ReleaseBlocked, release_entry, release_entrypoint, run_release
from .regime_calibration import (
    CONFIG_PER_REGIME,
    CONFIG_SHARED,
    COMBINE_BALANCED,
    COMBINE_COVER,
    DUPLICATION_TOLERANCE,
    DuplicationInvariance,
    RegimeCohort,
    RegimeCalibration,
    calibrate_by_regime,
    calibrate_per_regime,
    calibrate_regime,
    calibrate_regimes,
    check_duplication_invariance,
    normalize_cohorts,
    replicate_rows,
)
from .release_gate import (
    BatchRowConsistency,
    HoldoutValidation,
    ReleasePolicy,
    ReleaseReport,
    ReplaySample,
    TraceVerdict,
    check_batch_row_consistency,
    assert_batch_row_consistency,
    evaluate_holdout,
    make_release_policy,
    replay_one,
    replay_release,
    replay_traces,
    validate_holdout,
)

__all__ = [
    # 校准
    'RegimeCohort', 'RegimeCalibration', 'calibrate_regimes',
    'calibrate_by_regime', 'calibrate_regime', 'calibrate_per_regime',
    'normalize_cohorts', 'replicate_rows', 'combine_ranges',
    'check_duplication_invariance', 'DuplicationInvariance',
    'COMBINE_COVER', 'COMBINE_BALANCED',
    'CONFIG_PER_REGIME', 'CONFIG_SHARED', 'DUPLICATION_TOLERANCE',
    # 回放与门槛
    'ReleasePolicy', 'ReplaySample', 'ReleaseReport', 'TraceVerdict',
    'BatchRowConsistency', 'HoldoutValidation', 'ReleaseBlocked',
    'make_release_policy',
    'replay_release', 'replay_traces', 'replay_one',
    'check_batch_row_consistency', 'assert_batch_row_consistency',
    'validate_holdout', 'evaluate_holdout',
    # 分布定位
    'FirstDivergence', 'ColumnGap', 'ColumnDistribution',
    'distribution_gaps', 'first_distribution_divergence',
    'locate_distribution_divergence', 'locate_first_divergence',
    'locate_input_divergence',
    # 发布入口
    'release_entry', 'release_entrypoint', 'run_release',
]
