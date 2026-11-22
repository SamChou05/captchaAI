import CoreVideo
import Foundation
import ImageIO
import Vision

enum ExportError: Error {
  case unreadable, unsupportedFormat, wrongSize, inaccessibleBuffer
}

func now() -> Double {
  Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000
}

func writePixelBuffer(_ pixel: CVPixelBuffer, file: URL, byte: Bool) throws {
  let format = byte ? kCVPixelFormatType_OneComponent8 : kCVPixelFormatType_OneComponent32Float
  guard CVPixelBufferGetPixelFormatType(pixel) == format else {
    throw ExportError.unsupportedFormat
  }
  guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else {
    throw ExportError.inaccessibleBuffer
  }
  defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
  guard let address = CVPixelBufferGetBaseAddress(pixel) else {
    throw ExportError.inaccessibleBuffer
  }
  let stride = CVPixelBufferGetBytesPerRow(pixel)
  let count = CVPixelBufferGetWidth(pixel) * (byte ? 1 : 4)
  let height = CVPixelBufferGetHeight(pixel)
  var data = Data(capacity: height * count)
  for y in 0..<height {
    data.append(address.advanced(by: stride * y).assumingMemoryBound(to: UInt8.self), count: count)
  }
  try data.write(to: file)
}

func export(_ input: URL, folder: URL) throws -> [String: Any] {
  guard let source = CGImageSourceCreateWithURL(input as CFURL, nil),
    let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
  else { throw ExportError.unreadable }
  let handler = VNImageRequestHandler(cgImage: image, orientation: .up, options: [:])
  let request = VNGenerateForegroundInstanceMaskRequest()
  request.revision = VNGenerateForegroundInstanceMaskRequestRevision1
  let start = now()
  try handler.perform([request])
  var row: [String: Any] = [
    "source": input.lastPathComponent, "width": image.width, "height": image.height,
    "analysis_ms": now() - start, "revision": request.revision,
    "observations": request.results?.count ?? 0,
    "ids": [Int](), "scaled_ms": [Double](),
  ]
  guard let obs = request.results?.first else { return row }
  let dest = folder.appendingPathComponent(input.deletingPathExtension().lastPathComponent)
  try FileManager.default.createDirectory(at: dest, withIntermediateDirectories: true)
  let labels = obs.instanceMask
  row["native_width"] = CVPixelBufferGetWidth(labels)
  row["native_height"] = CVPixelBufferGetHeight(labels)
  row["ids"] = Array(obs.allInstances)
  try writePixelBuffer(labels, file: dest.appendingPathComponent("labels.u8"), byte: true)
  var times = [Double]()
  for ix in obs.allInstances {
    let start = now()
    let mask = try obs.generateScaledMaskForImage(
      forInstances: IndexSet(integer: ix), from: handler)
    times.append(now() - start)
    guard CVPixelBufferGetWidth(mask) == image.width && CVPixelBufferGetHeight(mask) == image.height
    else { throw ExportError.wrongSize }
    try writePixelBuffer(mask, file: dest.appendingPathComponent("\(ix).f32"), byte: false)
  }
  if obs.allInstances.count > 1 {
    let all = try obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler)
    try writePixelBuffer(all, file: dest.appendingPathComponent("all.f32"), byte: false)
  }
  row["scaled_ms"] = times
  return row
}

let source = URL(fileURLWithPath: CommandLine.arguments[1])
let folder = URL(fileURLWithPath: CommandLine.arguments[2])
try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
let images = try FileManager.default.contentsOfDirectory(
  at: source, includingPropertiesForKeys: nil
)
.filter { ["bmp", "jpg", "jpeg", "png"].contains($0.pathExtension.lowercased()) }
.sorted { $0.lastPathComponent < $1.lastPathComponent }
var report = [[String: Any]]()
var errors = 0
for image in images {
  do {
    let row = try autoreleasepool { try export(image, folder: folder) }
    report.append(row)
  } catch {
    errors += 1
    report.append(["source": image.lastPathComponent, "error": String(describing: error)])
  }
}
let json = try JSONSerialization.data(
  withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
try json.write(to: folder.appendingPathComponent("manifest.json"))
print("Processed \(images.count), errors \(errors)")
if errors > 0 { exit(1) }
