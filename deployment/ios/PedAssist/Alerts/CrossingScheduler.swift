import Foundation

/// Model 1 / Model 2 rates (team decision 2026-11-30, ped_assist/scheduler.py on feat/interpretation-m12): Model 1
/// 3 Hz normally and 5 Hz in crossing mode, Model 2 1 Hz and 7.5 Hz, as whole camera frames at 30 fps (every 10th / 6th
/// and 30th / 4th frame). Model 3 and the LiDAR rates are not touched. Crossing mode itself comes from ContextState
/// (Interpretation/ContextState.swift), read at each frame's capture time before its models are chosen
/// (UnifiedRuntime.schedule); a model's interval is counted from its last run (InferenceRunner.isDue).
enum CrossingScheduler {
    static let model1Every = (normal: 10, crossing: 6)
    static let model2Every = (normal: 30, crossing: 4)

    static func rates(crossing: Bool) -> (model1: Int, model2: Int) {
        crossing ? (model1Every.crossing, model2Every.crossing) : (model1Every.normal, model2Every.normal)
    }
}
