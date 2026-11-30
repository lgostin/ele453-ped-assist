import Foundation

/// Recording sessions live in the app's Documents/Recordings folder, which Finder (macOS), the Apple Devices app
/// (Windows) and the Files app can open (UIFileSharingEnabled). Nothing is uploaded anywhere by the app.
enum RecordingLibrary {
    static var root: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("Recordings")
    }

    static func newSessionFolder(now: Date = Date()) -> URL {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        return root.appendingPathComponent(f.string(from: now))
    }

    struct Entry: Identifiable {
        let url: URL
        let status: String
        let bytes: Int64
        var id: String { url.lastPathComponent }
    }

    static func sessions() -> [Entry] {
        let fm = FileManager.default
        let folders = (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        return folders.filter { $0.hasDirectoryPath }.sorted { $0.lastPathComponent > $1.lastPathComponent }.map { url in
            let json = (try? Data(contentsOf: url.appendingPathComponent("session.json")))
                .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            return Entry(url: url, status: json?["status"] as? String ?? "no session.json", bytes: size(of: url))
        }
    }

    static func size(of folder: URL) -> Int64 {
        let files = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [.fileSizeKey])
        var total: Int64 = 0
        while let f = files?.nextObject() as? URL {
            total += Int64((try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        return total
    }

    /// A zip of the session folder for the share sheet (AirDrop to a Mac, Save to Files). The system zips a
    /// folder when it is read "for uploading"; the copy is made in the temporary directory.
    static func zip(_ folder: URL) throws -> URL {
        var result: Result<URL, Error> = .failure(CocoaError(.fileReadUnknown))
        var coordinationError: NSError?
        NSFileCoordinator().coordinate(readingItemAt: folder, options: .forUploading, error: &coordinationError) { zipURL in
            let dest = FileManager.default.temporaryDirectory.appendingPathComponent(folder.lastPathComponent + ".zip")
            try? FileManager.default.removeItem(at: dest)
            result = Result { try FileManager.default.copyItem(at: zipURL, to: dest); return dest }
        }
        if let coordinationError { throw coordinationError }
        return try result.get()
    }

    static func delete(_ folder: URL) throws {
        try FileManager.default.removeItem(at: folder)
    }
}
