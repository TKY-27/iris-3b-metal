import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import os

/// Image decoding off the main thread, with downsampled results cached by size.
enum ImageFiles {
    private final class Cache: @unchecked Sendable {  // NSCache is thread-safe
        let images = NSCache<NSString, CGImage>()
        init() {
            images.totalCostLimit = 128 << 20
            images.countLimit = 256
        }
    }

    private static let cache = Cache()
    private static let decoding = DispatchQueue(label: "Iris.ThumbnailDecoder", qos: .userInitiated)

    /// The image at `url`, at most `maxPixels` on its long side and upright.
    /// Reattachments supply unique cache versions. Full-size images pass `cached: false`,
    /// since one 4096-pixel result would push every thumbnail out of the cache.
    static func thumbnail(of url: URL, maxPixels: Int, version: String? = nil, cached: Bool = true) async -> CGImage? {
        let key = cached ? "\(url.path)#\(maxPixels)#\(version ?? "")" : nil
        if let key, let image = cache.images.object(forKey: key as NSString) { return image }
        guard !Task.isCancelled else { return nil }
        // cards scrolled away skip decoding
        let cancelled = OSAllocatedUnfairLock(initialState: false)
        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                // Serial decoding bounds transient memory while scrolling.
                decoding.async {
                    continuation.resume(returning: cancelled.withLock { $0 } ? nil : decode(url, maxPixels: maxPixels, key: key))
                }
            }
        } onCancel: {
            cancelled.withLock { $0 = true }
        }
    }

    private static func decode(_ url: URL, maxPixels: Int, key: String?) -> CGImage? {
        if let key, let image = cache.images.object(forKey: key as NSString) { return image }
        guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixels,
        ]
        let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
        if let key, let image { cache.images.setObject(image, forKey: key as NSString, cost: image.bytesPerRow * image.height) }
        return image
    }

    private static let measured = OSAllocatedUnfairLock(initialState: [URL: CGSize]())

    /// The size `measure(_:)` found for a finished result, without touching the disk; results
    /// are written once, so the answer does not go stale.
    static func measuredSize(of url: URL) -> CGSize? {
        measured.withLock { $0[url] }
    }

    /// Reads a result's size off the main thread and remembers it for `measuredSize(of:)`.
    @discardableResult
    static func measure(_ url: URL) async -> CGSize? {
        if let known = measuredSize(of: url) { return known }
        let size = await Task.detached(priority: .utility) { pixelSize(of: url) }.value
        if let size { measured.withLock { $0[url] = size } }
        return size
    }

    /// Remembers the size of a result just written to `url` from the PNG in hand, so actions that
    /// depend on it are right before the card has measured the file.
    static func recordSize(of png: Data, for url: URL) {
        guard let source = CGImageSourceCreateWithData(png as CFData, nil), let size = pixelSize(of: source) else { return }
        measured.withLock { $0[url] = size }
    }

    /// Pixel size as shown, after any EXIF rotation, without decoding the image.
    static func pixelSize(of url: URL) -> CGSize? {
        CGImageSourceCreateWithURL(url as CFURL, nil).flatMap(pixelSize(of:))
    }

    private static func pixelSize(of source: CGImageSource) -> CGSize? {
        guard
            let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let width = properties[kCGImagePropertyPixelWidth] as? Int,
            let height = properties[kCGImagePropertyPixelHeight] as? Int
        else { return nil }
        // orientations 5 to 8 turn the image a quarter
        let turned = (properties[kCGImagePropertyOrientation] as? Int).map { (5...8).contains($0) } ?? false
        return turned ? CGSize(width: height, height: width) : CGSize(width: width, height: height)
    }

    /// Any image ImageIO reads (HEIC, RAW, TIFF, ...) as an upright PNG, which the engine accepts.
    ///
    /// The thumbnail path applies the EXIF orientation, as upstream's `exif_transpose` does;
    /// 4096 pixels keeps a camera photo's PNG under the engine's upload limit, and depth
    /// and upscaling look at no more than 1024 pixels of the long side by default.
    static func uploadPNG(from url: URL) throws -> Data {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 4096,
        ]
        guard
            let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
        else {
            throw CocoaError(.fileReadCorruptFile, userInfo: [NSFilePathErrorKey: url.path])
        }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw CocoaError(.fileWriteUnknown) }
        return data as Data
    }
}
