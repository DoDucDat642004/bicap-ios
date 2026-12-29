import Foundation
import CoreGraphics
import ImageIO

enum Raster {
    struct Image {
        let pixels: [UInt32]
        let width: Int
        let height: Int
    }

    static func decode(_ data: Data) throws -> Image {
        guard !data.isEmpty, data.count <= 24 * 1024 * 1024,
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int,
              (1...8192).contains(width), (1...8192).contains(height),
              width*height <= 24_000_000 else { throw CaptionFailure.invalidImage }
        let orientation = properties[kCGImagePropertyOrientation] as? Int ?? 1
        let cg: CGImage?
        if orientation == 1 {
            cg = CGImageSourceCreateImageAtIndex(source, 0, nil)
        } else {
            cg = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: max(width, height)
            ] as CFDictionary)
        }
        guard let cg, let space = CGColorSpace(name: CGColorSpace.sRGB) else { throw CaptionFailure.invalidImage }
        let w = cg.width, h = cg.height
        var rgba = [UInt8](repeating: 0, count: w*h*4)
        let drawn = rgba.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(data: buffer.baseAddress, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: w*4, space: space,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue) else { return false }
            context.interpolationQuality = .none
            context.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { throw CaptionFailure.invalidImage }
        let pixels = (0..<(w*h)).map { i in
            (UInt32(rgba[i*4]) << 16) | (UInt32(rgba[i*4+1]) << 8) | UInt32(rgba[i*4+2])
        }
        return Image(pixels: pixels, width: w, height: h)
    }

    static func input(_ data: Data) throws -> [Float] {
        let image = try decode(data)
        let resized = Bicubic.resize(image.pixels, width: image.width, height: image.height, size: Profile.imageSize)
        return Bicubic.normalize(resized)
    }
}

/// Matches Pillow's RGB separable antialiased bicubic and fixed-point rounding.
enum Bicubic {
    private static let shift = 22
    private static let one = 1 << 22

    private struct Kernel {
        let first: Int
        let weights: [Int]
    }

    private static func cubic(_ x: Double) -> Double {
        let t = abs(x)
        if t < 1 { return ((1.5 * t - 2.5) * t) * t + 1 }
        if t < 2 { return (((-0.5 * t + 2.5) * t - 4) * t + 2) }
        return 0
    }

    private static func kernels(_ src: Int, _ dest: Int) -> [Kernel] {
        let scale = Double(src) / Double(dest)
        let filter = max(1, scale)
        let support = 2*filter
        return (0..<dest).map { index in
            let center = (Double(index)+0.5)*scale
            let first = min(src, max(0, Int(floor(center-support+0.5))))
            let limit = min(src, max(first, Int(floor(center+support+0.5))))
            let weights = (first..<limit).map { cubic((Double($0)+0.5-center)/filter) }
            let total = weights.reduce(0, +)
            return Kernel(first: first, weights: weights.map {
                let weight = $0/total*Double(one)
                return Int(weight + (weight < 0 ? -0.5 : 0.5))
            })
        }
    }

    static func resize(_ pixels: [UInt32], width: Int, height: Int, size: Int) -> [UInt32] {
        precondition(width > 0 && height > 0 && pixels.count == width*height && size > 0)
        if width == size && height == size { return pixels }
        let x = kernels(width, size), y = kernels(height, size)
        var horizontal = [UInt32](repeating: 0, count: size*height)
        func channel(_ p: UInt32, _ shift: Int) -> Int { Int((p >> shift) & 255) }
        func pack(_ r: Int, _ g: Int, _ b: Int) -> UInt32 {
            func clamp(_ v: Int) -> UInt32 { UInt32(min(255, max(0, v >> shift))) }
            return (clamp(r)<<16) | (clamp(g)<<8) | clamp(b)
        }
        for row in 0..<height {
            for col in 0..<size {
                let k = x[col]
                var r = one/2, g = one/2, b = one/2
                for (j, weight) in k.weights.enumerated() {
                    let p = pixels[row * width + k.first + j]
                    r += channel(p, 16) * weight
                    g += channel(p, 8) * weight
                    b += channel(p, 0) * weight
                }
                horizontal[row * size + col] = pack(r, g, b)
            }
        }
        var output = [UInt32](repeating: 0, count: size * size)
        for row in 0..<size {
            let k = y[row]
            for col in 0..<size {
                var r = one / 2, g = one / 2, b = one / 2
                for (j, weight) in k.weights.enumerated() {
                    let p = horizontal[(k.first + j) * size + col]
                    r += channel(p, 16) * weight
                    g += channel(p, 8) * weight
                    b += channel(p, 0) * weight
                }
                output[row*size+col] = pack(r,g,b)
            }
        }
        return output
    }

    static func normalize(_ pixels: [UInt32]) -> [Float] {
        let means: [Float] = [0.485, 0.456, 0.406], std: [Float] = [0.229, 0.224, 0.225]
        let n = pixels.count
        return (0..<(3*n)).map { index in
            let channel = index/n
            let value = Float((pixels[index%n] >> (16-channel*8)) & 255) / 255
            return (value-means[channel])/std[channel]
        }
    }
}
