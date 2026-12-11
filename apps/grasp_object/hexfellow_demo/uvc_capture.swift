// Native capture for the local USB stereo demo. The Python service requests
// one frame at a time. Only buffers newer than that request may cross the pipe.
import Foundation
import AVFoundation
import CoreMedia
import CoreVideo

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

func devices() -> [AVCaptureDevice] {
    return AVCaptureDevice.DiscoverySession(deviceTypes: [.external],
                    mediaType: .video, position: .unspecified).devices
}

func sizeOf(_ format: AVCaptureDevice.Format) -> CMVideoDimensions {
    return CMVideoFormatDescriptionGetDimensions(format.formatDescription)
}

final class FrameReader: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session: AVCaptureSession
    let width: Int
    let height: Int
    let lock = NSCondition()
    var after: CMTime?
    var frame: Data?
    init(_ session: AVCaptureSession, _ width: Int, _ height: Int) {
        self.session = session
        self.width = width
        self.height = height
    }

    func read() -> Data? {
        lock.lock()
        defer { lock.unlock() }
        frame = nil
        after = CMClockGetTime(CMClockGetHostTimeClock())
        let end = Date(timeIntervalSinceNow: 0.5)
        while frame == nil && lock.wait(until: end) {}
        after = nil
        return frame
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        lock.lock()
        defer { lock.unlock() }
        guard let after = after, frame == nil, let clock = session.synchronizationClock,
              let pixel = CMSampleBufferGetImageBuffer(sample) else { return }
        let host = CMClockGetHostTimeClock()
        let stamp = CMSyncConvertTime(CMSampleBufferGetPresentationTimeStamp(sample),
                                      from: clock, to: host)
        guard stamp.isNumeric && stamp >= after && stamp <= CMClockGetTime(host) else { return }
        let actualWidth = CVPixelBufferGetWidth(pixel), actualHeight = CVPixelBufferGetHeight(pixel)
        guard actualWidth == width, actualHeight == height,
              CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_32BGRA else {
            fail("Expected packed BGRA \(width)x\(height), received \(actualWidth)x\(actualHeight) with pixel format \(CVPixelBufferGetPixelFormatType(pixel))")
        }
        guard let input = session.inputs.first as? AVCaptureDeviceInput,
              sizeOf(input.device.activeFormat).width == width,
              sizeOf(input.device.activeFormat).height == height else {
            fail("The ZED sensor changed its native format during capture")
        }
        guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else { return }
        defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
        guard let raw = CVPixelBufferGetBaseAddress(pixel) else { return }
        let stride = CVPixelBufferGetBytesPerRow(pixel)
        var data = Data(capacity: width * height * 4)
        for y in 0..<height {
            data.append(raw.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self), count: width * 4)
        }
        frame = data
        lock.signal()
    }
}

let args = Array(CommandLine.arguments.dropFirst())
if args == ["devices"] {
    for device in devices() {
        let formats = Set(device.formats.map { f in
            let size = sizeOf(f)
            return "\(size.width)x\(size.height)"
        })
        print("\(device.localizedName)\t\(device.uniqueID)\t\(formats.sorted().joined(separator: ", "))")
    }
    exit(0)
}

guard args.count == 4, let width = Int(args[2]), let height = Int(args[3]),
      let device = devices().first(where: { $0.uniqueID == args[0] && $0.localizedName == args[1] }),
      let format = device.formats.first(where: { sizeOf($0).width == width && sizeOf($0).height == height })
      else { fail("Calibrated external camera ID/name or native stereo format unavailable") }
if AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined {
    let permission = DispatchSemaphore(value: 0)
    AVCaptureDevice.requestAccess(for: .video) { _ in permission.signal() }
    permission.wait()
}
guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
    fail("Allow camera access for this terminal in macOS Privacy & Security settings")
}
let session = AVCaptureSession()
let input = try AVCaptureDeviceInput(device: device)
let output = AVCaptureVideoDataOutput()
let reader = FrameReader(session, width, height)
session.beginConfiguration()
guard session.canAddInput(input), session.canAddOutput(output) else { fail("Camera input/output unavailable") }
session.addInput(input)
session.addOutput(output)
try device.lockForConfiguration()
device.activeFormat = format
device.unlockForConfiguration()
output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                        kCVPixelBufferWidthKey as String: width,
                        kCVPixelBufferHeightKey as String: height]
output.alwaysDiscardsLateVideoFrames = true
if let conn = output.connection(with: .video), conn.isVideoMirroringSupported {
    conn.automaticallyAdjustsVideoMirroring = false
    conn.isVideoMirrored = false
}
output.setSampleBufferDelegate(reader, queue: DispatchQueue(label: "hexfellow.stereo.frames"))
session.commitConfiguration()
session.startRunning()
// The macOS session preset may choose the camera's default format on start.
// Pin the input after startup as well, before accepting the first frame.
if device.activeFormat != format {
    try device.lockForConfiguration()
    device.activeFormat = format
    device.unlockForConfiguration()
}
FileHandle.standardOutput.write(Data("READY\n".utf8))
while let command = readLine(), command == "frame" {
    let bytes = reader.read() ?? Data()
    var size = UInt32(bytes.count).bigEndian
    withUnsafeBytes(of: &size) { FileHandle.standardOutput.write(Data($0)) }
    if !bytes.isEmpty { FileHandle.standardOutput.write(bytes) }
}
session.stopRunning()
