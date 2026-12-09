// ares_rx — speech-to-text helper for ARES. NDJSON events on stdout, diagnostics on stderr.
//   ares_rx --file <path> [--locale en-IN]   transcribe a file, exit 0
//   ares_rx [--locale en-IN]                 microphone until "stop" on stdin
// Events: volatile, final, level (microphone only), error (with a code), done.
// Build: swiftc -O ares/rx/ares_rx.swift -o ares/rx/ares_rx
// Do not call any SFSpeechRecognizer API here: it triggers a Speech Recognition
// permission check that SpeechAnalyzer does not need.
import AVFoundation
import Foundation
import Speech

// MARK: output

let outLock = NSLock()

func emit(_ obj: [String: Any]) {
    let data = try! JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
    outLock.lock()
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data([0x0A]))
    outLock.unlock()
}

func diag(_ s: String) {
    FileHandle.standardError.write(Data("ares_rx: \(s)\n".utf8))
}

/// `code` is "mic" when the microphone is the problem (the app then says how to allow it).
func fail(_ s: String, code: String = "error") -> Never {
    emit(["type": "error", "code": code, "text": s])
    exit(1)
}

let t0 = Date()
func elapsed() -> String { String(format: "%.3fs", Date().timeIntervalSince(t0)) }

// MARK: arguments

struct Args {
    var file: String?
    var locale = "en-IN"
}

func parseArgs() -> Args {
    var a = Args()
    var it = CommandLine.arguments.dropFirst().makeIterator()
    while let k = it.next() {
        guard let v = it.next() else { fail("missing value for \(k)") }
        switch k {
        case "--file": a.file = v
        case "--locale": a.locale = v
        default: fail("unknown argument \(k)")
        }
    }
    return a
}

// MARK: audio conversion

final class Converter {
    let converter: AVAudioConverter?
    let outFormat: AVAudioFormat

    init(from inFormat: AVAudioFormat, to outFormat: AVAudioFormat) {
        self.outFormat = outFormat
        if inFormat == outFormat {
            converter = nil
        } else {
            guard let c = AVAudioConverter(from: inFormat, to: outFormat) else {
                fail("cannot convert \(inFormat) to \(outFormat)")
            }
            converter = c
        }
    }

    func convert(_ buf: AVAudioPCMBuffer) -> AVAudioPCMBuffer {
        guard let converter else { return buf }
        let ratio = outFormat.sampleRate / buf.format.sampleRate
        let cap = AVAudioFrameCount((Double(buf.frameLength) * ratio).rounded(.up)) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: cap) else {
            fail("cannot allocate output buffer")
        }
        var fed = false
        var err: NSError?
        let status = converter.convert(to: out, error: &err) { _, inStatus in
            if fed {
                inStatus.pointee = .noDataNow
                return nil
            }
            fed = true
            inStatus.pointee = .haveData
            return buf
        }
        if status == .error { fail("conversion failed: \(err?.localizedDescription ?? "unknown")") }
        return out
    }
}

// MARK: shared transcription core

func makeTranscriber(_ localeId: String) async -> SpeechTranscriber {
    guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: localeId)) else {
        fail("locale \(localeId) not supported by SpeechTranscriber")
    }
    diag("\(elapsed()) locale resolved: \(locale.identifier)")
    let tx = SpeechTranscriber(locale: locale, preset: .progressiveTranscription)
    let installed = await SpeechTranscriber.installedLocales.map(\.identifier)
    let reserved = await AssetInventory.reservedLocales.map(\.identifier)
    let status = await AssetInventory.status(forModules: [tx])
    diag("\(elapsed()) installed=\(installed) reserved=\(reserved) status=\(status)")
    do {
        if let req = try await AssetInventory.assetInstallationRequest(supporting: [tx]) {
            diag("\(elapsed()) asset install request issued; downloading")
            try await req.downloadAndInstall()
            diag("\(elapsed()) asset install done")
        } else {
            diag("\(elapsed()) no asset install needed")
        }
    } catch {
        fail("asset install failed: \(error)")
    }
    return tx
}

/// Runs the analyzer over `inputs`; `produce` feeds the stream and returns when input has ended.
func transcribe(tx: SpeechTranscriber, inputs: AsyncStream<AnalyzerInput>,
                produce: @escaping () async -> Void) async {
    let resultsTask = Task {
        for try await r in tx.results {
            emit(["type": r.isFinal ? "final" : "volatile", "text": String(r.text.characters)])
        }
    }
    do {
        let analyzer = SpeechAnalyzer(modules: [tx])
        try await analyzer.start(inputSequence: inputs)
        diag("\(elapsed()) analyzer started")
        await produce()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        diag("\(elapsed()) analyzer finalized")
        try await resultsTask.value
    } catch {
        fail("transcription failed: \(error)")
    }
    emit(["type": "done"])
}

// MARK: file mode

func runFile(path: String, tx: SpeechTranscriber) async {
    let file: AVAudioFile
    do { file = try AVAudioFile(forReading: URL(fileURLWithPath: path)) } catch {
        fail("cannot open \(path): \(error.localizedDescription)")
    }
    let inFormat = file.processingFormat
    guard let fmt = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [tx], considering: inFormat) else {
        fail("no compatible analyzer audio format")
    }
    diag("\(elapsed()) file format \(inFormat) -> analyzer format \(fmt)")
    let conv = Converter(from: inFormat, to: fmt)
    let (inputs, feed) = AsyncStream<AnalyzerInput>.makeStream()
    await transcribe(tx: tx, inputs: inputs) {
        let chunk: AVAudioFrameCount = 8192
        while file.framePosition < file.length {
            guard let buf = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: chunk) else {
                fail("cannot allocate read buffer")
            }
            do { try file.read(into: buf, frameCount: chunk) } catch {
                fail("read failed: \(error.localizedDescription)")
            }
            if buf.frameLength == 0 { break }
            feed.yield(AnalyzerInput(buffer: conv.convert(buf)))
        }
        feed.finish()
    }
}

// MARK: microphone mode (compiled and reviewed, but never yet executed: it needs the owner's microphone permission)

final class MicMonitor {
    let sampleRate: Double
    let window: Int
    var framesSeen = 0
    var anyNonZero = false
    var winSum: Float = 0
    var winFrames = 0

    init(sampleRate: Double) {
        self.sampleRate = sampleRate
        window = Int(sampleRate / 15)
    }

    /// Emits one level per 1/15 s of audio (tap buffers are 100-400 ms, so several per buffer).
    /// Returns false once the first second has been entirely exact zeros (macOS's denied-mic signal).
    func observe(_ buf: AVAudioPCMBuffer) -> Bool {
        guard let ch = buf.floatChannelData else { fail("microphone format is not float: \(buf.format)", code: "mic") }
        for i in 0..<Int(buf.frameLength) {
            let s = ch[0][i]
            if s != 0 { anyNonZero = true }
            winSum += s * s
            winFrames += 1
            if winFrames == window {
                let rms = (winSum / Float(window)).squareRoot()
                let db = rms > 0 ? 20 * log10(rms) : -160
                emit(["type": "level", "db": (Double(db) * 10).rounded() / 10])
                winSum = 0
                winFrames = 0
            }
        }
        framesSeen += Int(buf.frameLength)
        return anyNonZero || Double(framesSeen) < sampleRate
    }
}

func runMic(tx: SpeechTranscriber) async {
    switch AVCaptureDevice.authorizationStatus(for: .audio) {
    case .denied, .restricted: fail("microphone access denied", code: "mic")
    default: break
    }
    let engine = AVAudioEngine()
    let input = engine.inputNode
    let inFormat = input.outputFormat(forBus: 0)
    guard inFormat.sampleRate > 0, inFormat.channelCount > 0 else { fail("no microphone input", code: "mic") }
    guard let fmt = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [tx], considering: inFormat) else {
        fail("no compatible analyzer audio format")
    }
    let conv = Converter(from: inFormat, to: fmt)
    let monitor = MicMonitor(sampleRate: inFormat.sampleRate)
    let (inputs, feed) = AsyncStream<AnalyzerInput>.makeStream()
    input.installTap(onBus: 0, bufferSize: AVAudioFrameCount(inFormat.sampleRate / 10), format: inFormat) { buf, _ in
        if !monitor.observe(buf) { fail("microphone delivered only silence", code: "mic") }
        feed.yield(AnalyzerInput(buffer: conv.convert(buf)))
    }
    engine.prepare()
    do { try engine.start() } catch { fail("audio engine start failed: \(error.localizedDescription)", code: "mic") }
    await transcribe(tx: tx, inputs: inputs) {
        await waitForStop()
        engine.stop()
        input.removeTap(onBus: 0)
        feed.finish()
    }
}

func waitForStop() async {
    await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
        Thread.detachNewThread {
            while let line = readLine() {
                if line.trimmingCharacters(in: .whitespaces) == "stop" { break }
            }
            c.resume()
        }
    }
}

// MARK: main

let args = parseArgs()
let tx = await makeTranscriber(args.locale)
if let path = args.file {
    await runFile(path: path, tx: tx)
} else {
    await runMic(tx: tx)
}
diag("\(elapsed()) exit")
exit(0)
