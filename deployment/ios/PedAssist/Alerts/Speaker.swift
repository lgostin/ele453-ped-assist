import AVFoundation

/// Port of ped_assist/feedback/speech.py: one message at a time from a priority queue (lowest priority number first),
/// alerts older than maxAgeS dropped because they describe a scene that no longer exists, queued duplicates of the
/// spoken key dropped, and any text outside Phrases.allowed refused. Speech is off unless switched on; the log keeps
/// what was (or would have been) said, for the developer panel. Main thread.
/// Pedestrian signal alerts (WALK, DON'T WALK, signal uncertain) are never spoken while Model 2 and its interpretation
/// are being validated (team decision 2026-12-01): they are logged and shown, and counted in `withheld`. This is a hard
/// block, independent of the speech toggle and of the gates. Every other alert is spoken only when its capability's
/// gate is on (SpeechGates, all off by default); a gated alert is logged and counted in `gated`.
final class Speaker {
    var speechOn = false
    static let signalSpeech = false                 // provisional Model 2 and scaffold interpretation: keep off
    private(set) var withheld = 0                   // signal alerts logged but not spoken while speech is on
    var gates = SpeechGates()
    private(set) var gated = 0                      // alerts logged but not spoken because their gate is off
    let maxAgeS = 1.5
    private(set) var log: [Alert] = []              // last 20 alerts taken from the queue
    private var queue: [Alert] = []
    private var busyUntil = -1e9
    private let synthesizer = AVSpeechSynthesizer()

    private(set) var refused = 0                    // non-whitelisted messages dropped (a programming error)

    /// Refuses (drops and counts) anything not whitelisted: it is never spoken.
    func push(_ alerts: [Alert]) {
        for a in alerts {
            guard Phrases.isAllowed(a.message) else {
                refused += 1
                continue
            }
            queue.append(a)
        }
    }

    /// Takes the next alert when the previous one has finished; t on the camera clock.
    @discardableResult
    func tick(t: Double) -> Alert? {
        queue.removeAll { t - $0.t > maxAgeS }
        guard t >= busyUntil, !synthesizer.isSpeaking, !queue.isEmpty else { return nil }
        queue.sort { ($0.priority, $0.t) < ($1.priority, $1.t) }
        let a = queue.removeFirst()
        queue.removeAll { $0.key == a.key }
        busyUntil = t + 0.3 + 0.33 * Double(a.message.split(separator: " ").count)   // speech.py est_duration
        log.append(a)
        if log.count > 20 { log.removeFirst() }
        let signal = a.capability == .signal || a.key.hasPrefix("signal")
        let gateOff = !signal && !gates.allows(a.capability)
        if speechOn && signal { withheld += 1 }
        if speechOn && gateOff { gated += 1 }
        if speechOn && !signal && !gateOff {
            try? AVAudioSession.sharedInstance().setCategory(.playback, options: [.duckOthers])
            synthesizer.speak(AVSpeechUtterance(string: a.message))
        }
        return a
    }
}
