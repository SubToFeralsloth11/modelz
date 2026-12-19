// Modelz.app: shows which coding agents are running, what each is working on, and what they are modeling
// with modelz. Bundles its own modelz (Contents/Resources/modelz/bin/modelz).
import AppKit
import Darwin
import SwiftUI
import UniformTypeIdentifiers

// executable name -> display name. Keep in sync with AGENTS in src/modelz/activity.py.
let AGENTS: [String: String] = [
    "omp": "omp", "claude": "Claude Code", "codex": "Codex", "gemini": "Gemini CLI", "opencode": "opencode",
    "cursor-agent": "Cursor Agent", "aider": "Aider", "goose": "Goose", "amp": "Amp",
]
let INTERPRETERS: Set<String> = ["node", "bun", "deno", "python", "python3"]
let HOME = FileManager.default.homeDirectoryForCurrentUser.path
let ACTIVITY_DIR = ProcessInfo.processInfo.environment["MODELZ_ACTIVITY_DIR"] ?? HOME + "/.modelz/activity"

// MARK: - Data

struct AgentRef: Codable, Hashable {
    var kind: String
    var name: String
    var pid: Int?
}

/// One modelz command, written by src/modelz/activity.py.
struct Activity: Codable, Identifiable {
    var file = ""
    var id: String { file }
    var pid: Int
    var cmd: String
    var script: String?
    var cwd: String?
    var agent: AgentRef?
    var session_file: String?
    var state: String
    var started: Double
    var finished: Double?
    var ok: Bool?
    var status: String?
    var warnings: Int?
    var failed: Int?
    var parts: Int?
    var tris: Int?
    var images: [String]?
    var report: String?
    var out: String?
    var error: String?

    enum CodingKeys: String, CodingKey {
        case pid, cmd, script, cwd, agent, session_file, state, started, finished, ok, status, warnings, failed, parts,
             tris, images, report, out, error
    }

    /// Running according to the record and the modelz process still exists.
    var isRunning: Bool { state == "running" && processAlive(pid) }
    var scriptName: String { script.map { ($0 as NSString).lastPathComponent } ?? "(no script)" }
    var lastTime: Date { Date(timeIntervalSince1970: finished ?? started) }
    var sheet: String? {
        if let s = images?.first(where: { $0.hasSuffix("/sheet.png") }) { return s }
        guard let script else { return nil }
        let p = (script as NSString).deletingPathExtension + ".modelz/sheet.png"
        return FileManager.default.fileExists(atPath: p) ? p : nil
    }
}

struct Agent: Identifiable {
    let pid: Int
    let kind: String
    let uptime: String
    var cwd: String?
    var sessionFile: String?
    var title: String?
    var activity: [Activity] = []  // newest first
    var id: Int { pid }
    var name: String { AGENTS[kind] ?? kind }
    var project: String { cwd.map { ($0 as NSString).lastPathComponent } ?? "?" }
    var latest: Activity? { activity.first }
    /// Used modelz in the last 15 minutes, or is building right now.
    var modelingNow: Bool {
        guard let a = latest else { return false }
        return a.isRunning || Date().timeIntervalSince(a.lastTime) < 15 * 60
    }
}

/// Modelz activity whose agent is no longer running (or that had no agent).
struct PastGroup: Identifiable {
    let id: String
    let title: String
    let activity: [Activity]
}

struct Snapshot {
    var agents: [Agent] = []
    var past: [PastGroup] = []
}

func processAlive(_ pid: Int) -> Bool { kill(pid_t(pid), 0) == 0 || errno == EPERM }

// MARK: - Scanning

enum Scanner {
    static func run(_ exe: String, _ args: [String]) -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: exe)
        p.arguments = args
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return "" }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return String(decoding: data, as: UTF8.self)
    }

    static func agentKind(_ args: Substring) -> String? {
        let toks = args.split(separator: " ", maxSplits: 3)
        guard let first = toks.first else { return nil }
        let exe = (String(first) as NSString).lastPathComponent
        if AGENTS[exe] != nil { return exe }
        guard INTERPRETERS.contains(exe) || exe.hasPrefix("python") else { return nil }
        for t in toks.dropFirst().prefix(2) {
            let low = t.lowercased()
            if low.contains("claude-code") { return "claude" }
            if low.contains("@openai/codex") { return "codex" }
            let name = ((low as NSString).lastPathComponent as NSString).deletingPathExtension
            if AGENTS[name] != nil { return name }
        }
        return nil
    }

    /// "[[dd-]hh:]mm:ss" -> "2d 3h", "3h 12m", "4m".
    static func uptime(_ etime: Substring) -> String {
        var days = 0
        var rest = etime
        if let dash = etime.firstIndex(of: "-") {
            days = Int(etime[..<dash]) ?? 0
            rest = etime[etime.index(after: dash)...]
        }
        let f = rest.split(separator: ":").compactMap { Int($0) }
        let h = f.count == 3 ? f[0] : 0
        let m = f.count >= 2 ? f[f.count - 2] : 0
        if days > 0 { return "\(days)d \(h)h" }
        if h > 0 { return "\(h)h \(m)m" }
        return "\(max(m, 1))m"
    }

    static func readHead(_ path: String, _ bytes: Int) -> Data? {
        guard let fh = FileHandle(forReadingAtPath: path) else { return nil }
        defer { try? fh.close() }
        return try? fh.read(upToCount: bytes)
    }

    static func clean(_ s: String) -> String {
        let scalars = s.unicodeScalars.filter { !(0xE000...0xF8FF).contains($0.value) && $0.value < 0xF0000 }
        let t = String(String.UnicodeScalarView(scalars)).split(whereSeparator: \.isNewline).first.map(String.init) ?? ""
        let trimmed = t.trimmingCharacters(in: .whitespaces)
        return trimmed.count > 160 ? String(trimmed.prefix(157)) + "…" : trimmed
    }

    /// Text of a user message in Claude Code / Codex / omp transcript line formats.
    static func userText(_ obj: [String: Any]) -> String? {
        var msg = obj["message"] as? [String: Any] ?? obj["payload"] as? [String: Any] ?? obj
        if let inner = msg["message"] as? [String: Any] { msg = inner }
        guard msg["role"] as? String == "user" || obj["type"] as? String == "user" else { return nil }
        var texts: [String] = []
        if let s = msg["content"] as? String { texts = [s] }
        if let arr = msg["content"] as? [[String: Any]] { texts = arr.compactMap { $0["text"] as? String } }
        return texts.first { t in
            let s = t.trimmingCharacters(in: .whitespacesAndNewlines)
            return !s.isEmpty && !s.hasPrefix("<") && !s.hasPrefix("#")
        }
    }

    /// What the session is about: its title if the agent writes one, else the first user prompt.
    static func sessionTitle(_ path: String) -> String? {
        guard let data = readHead(path, 512 * 1024) else { return nil }
        var firstPrompt: String?
        for line in data.split(separator: UInt8(ascii: "\n")) {
            guard let obj = (try? JSONSerialization.jsonObject(with: line)) as? [String: Any] else { continue }
            let type = obj["type"] as? String
            if type == "title" || type == "summary" || type == "custom-title" || type == "ai-title",
               let t = (obj["title"] ?? obj["summary"] ?? obj["customTitle"] ?? obj["aiTitle"]) as? String,
               !clean(t).isEmpty
            {
                return clean(t)
            }
            if firstPrompt == nil, let t = userText(obj) { firstPrompt = clean(t) }
        }
        return firstPrompt
    }

    /// Newest Claude Code transcript for a working directory.
    static func claudeSession(cwd: String) -> String? {
        let dir = HOME + "/.claude/projects/" + cwd.map { $0 == "/" || $0 == "." ? "-" : $0 }.map(String.init).joined()
        let fm = FileManager.default
        guard let names = try? fm.contentsOfDirectory(atPath: dir) else { return nil }
        return names.filter { $0.hasSuffix(".jsonl") }.map { dir + "/" + $0 }.max { a, b in
            let da = (try? fm.attributesOfItem(atPath: a)[.modificationDate] as? Date) ?? .distantPast
            let db = (try? fm.attributesOfItem(atPath: b)[.modificationDate] as? Date) ?? .distantPast
            return da < db
        }
    }

    static func loadActivity() -> [Activity] {
        let fm = FileManager.default
        guard let names = try? fm.contentsOfDirectory(atPath: ACTIVITY_DIR) else { return [] }
        let dec = JSONDecoder()
        return names.filter { $0.hasSuffix(".json") }.compactMap { n -> Activity? in
            let path = ACTIVITY_DIR + "/" + n
            guard let d = fm.contents(atPath: path), var a = try? dec.decode(Activity.self, from: d) else { return nil }
            a.file = path
            return a
        }.sorted { $0.started > $1.started }
    }

    static func scan() -> Snapshot {
        // 1. Agent processes: skip launchd children (daemons) and helpers spawned by an agent of the same kind.
        var procs: [Int: (ppid: Int, etime: Substring, kind: String?)] = [:]
        for line in run("/bin/ps", ["-axww", "-o", "pid=,ppid=,etime=,args="]).split(separator: "\n") {
            let f = line.split(separator: " ", maxSplits: 3)
            guard f.count == 4, let pid = Int(f[0]), let ppid = Int(f[1]) else { continue }
            procs[pid] = (ppid, f[2], agentKind(f[3]))
        }
        var agents: [Agent] = procs.compactMap { pid, p in
            guard let kind = p.kind, p.ppid != 1, procs[p.ppid]?.kind != kind else { return nil }
            return Agent(pid: pid, kind: kind, uptime: uptime(p.etime))
        }

        // 2. Working directory and open transcript of each agent.
        if !agents.isEmpty {
            let pids = agents.map { String($0.pid) }.joined(separator: ",")
            var cwd: [Int: String] = [:], session: [Int: String] = [:]
            var pid = 0, fd = ""
            for line in run("/usr/sbin/lsof", ["-n", "-P", "-w", "-p", pids, "-Fpfn"]).split(separator: "\n") {
                guard let tag = line.first else { continue }
                let v = String(line.dropFirst())
                switch tag {
                case "p": pid = Int(v) ?? 0
                case "f": fd = v
                case "n":
                    if fd == "cwd" { cwd[pid] = v }
                    if v.hasSuffix(".jsonl"),
                       v.contains("/.omp/agent/sessions/") || v.contains("/.claude/projects/") || v.contains("/.codex/sessions/")
                    {
                        session[pid] = v
                    }
                default: break
                }
            }
            for i in agents.indices {
                agents[i].cwd = cwd[agents[i].pid]
                agents[i].sessionFile = session[agents[i].pid]
            }
        }

        // 3. Attach modelz activity to its agent; the rest is "earlier".
        var byPid: [Int: [Activity]] = [:]
        var leftover: [Activity] = []
        let live = Set(agents.map(\.pid))
        for a in loadActivity() {
            if let p = a.agent?.pid, live.contains(p) { byPid[p, default: []].append(a) } else { leftover.append(a) }
        }
        for i in agents.indices {
            agents[i].activity = byPid[agents[i].pid] ?? []
            if agents[i].sessionFile == nil {
                agents[i].sessionFile = agents[i].activity.lazy.compactMap(\.session_file).first
                    ?? (agents[i].kind == "claude" ? agents[i].cwd.flatMap { claudeSession(cwd: $0) } : nil)
            }
            agents[i].title = agents[i].sessionFile.flatMap(sessionTitle)
        }
        agents.sort { a, b in
            if a.modelingNow != b.modelingNow { return a.modelingNow }
            return (a.latest?.lastTime ?? .distantPast, b.pid) > (b.latest?.lastTime ?? .distantPast, a.pid)
        }

        var groups: [String: [Activity]] = [:]
        for a in leftover {
            groups[a.agent.map { "\($0.kind)-\($0.pid ?? 0)" } ?? "none", default: []].append(a)
        }
        let past = groups.map { key, acts -> PastGroup in
            let first = acts[0]
            var title = first.agent.map { a in a.name + (a.pid.map { " (pid \($0), ended)" } ?? "") } ?? "No agent (terminal or Modelz app)"
            if let s = acts.lazy.compactMap(\.session_file).first.flatMap(sessionTitle) { title += " · " + s }
            return PastGroup(id: key, title: title, activity: acts)
        }.sorted { $0.activity[0].started > $1.activity[0].started }
        return Snapshot(agents: agents, past: past)
    }
}

// MARK: - Store

@MainActor
final class Store: ObservableObject {
    @Published var snap = Snapshot()
    @Published var scanned = false
    @Published var buildOutput: BuildOutput?
    @Published var building = false
    private var scanning = false
    private var timer: Timer?
    private var images: [String: (Date, NSImage)] = [:]

    struct BuildOutput: Identifiable {
        let id = UUID()
        let script: String
        let report: String
        let sheet: String?
    }

    /// The modelz command inside this app bundle.
    static var bundledModelz: String? {
        guard let r = Bundle.main.resourcePath else { return nil }
        let p = r + "/modelz/bin/modelz"
        return FileManager.default.isExecutableFile(atPath: p) ? p : nil
    }

    init() {
        refresh()
        timer = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refresh() }
        }
    }

    func refresh() {
        guard !scanning else { return }
        scanning = true
        Task.detached(priority: .utility) {
            let s = Scanner.scan()
            await MainActor.run {
                self.snap = s
                self.scanned = true
                self.scanning = false
            }
        }
    }

    func image(_ path: String) -> NSImage? {
        guard let m = try? FileManager.default.attributesOfItem(atPath: path)[.modificationDate] as? Date else { return nil }
        if let (t, img) = images[path], t == m { return img }
        guard let img = NSImage(contentsOfFile: path) else { return nil }
        images[path] = (m, img)
        return img
    }

    func pickAndBuild() {
        guard let modelz = Store.bundledModelz else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.pythonScript]
        panel.message = "Choose a modelz script to build"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        building = true
        Task.detached {
            let report = Scanner.run(modelz, ["build", url.path])
            let sheet = url.deletingPathExtension().path + ".modelz/sheet.png"
            await MainActor.run {
                self.building = false
                self.buildOutput = BuildOutput(script: url.lastPathComponent, report: report,
                                               sheet: FileManager.default.fileExists(atPath: sheet) ? sheet : nil)
                self.refresh()
            }
        }
    }

    func installCLI() {
        guard let modelz = Store.bundledModelz else { return }
        let dir = HOME + "/.local/bin", dst = dir + "/modelz"
        let fm = FileManager.default
        let existing = (try? fm.destinationOfSymbolicLink(atPath: dst)) ?? (fm.fileExists(atPath: dst) ? dst : nil)
        let alert = NSAlert()
        alert.messageText = "Install the modelz command?"
        alert.informativeText = "Links \(dst) to the modelz bundled in this app."
            + (existing.map { "\n\nThe current \(dst) (\($0)) is moved to \(dst).before-app." } ?? "")
        alert.addButton(withTitle: "Install")
        alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        do {
            try fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
            if existing != nil {
                try? fm.removeItem(atPath: dst + ".before-app")
                try fm.moveItem(atPath: dst, toPath: dst + ".before-app")
            }
            try fm.createSymbolicLink(atPath: dst, withDestinationPath: modelz)
        } catch {
            NSAlert(error: error).runModal()
        }
    }
}

// MARK: - Views

func open(_ path: String) { NSWorkspace.shared.open(URL(fileURLWithPath: path)) }
func reveal(_ path: String) { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)]) }

func ago(_ d: Date) -> String {
    let s = Int(Date().timeIntervalSince(d))
    if s < 60 { return "just now" }
    if s < 3600 { return "\(s / 60)m ago" }
    if s < 86400 { return "\(s / 3600)h ago" }
    return "\(s / 86400)d ago"
}

struct StatTile: View {
    let value: Int
    let label: String
    let tint: Color
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("\(value)").font(.system(size: 30, weight: .semibold, design: .rounded)).foregroundStyle(tint)
            Text(label).font(.callout).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 10).fill(.quaternary.opacity(0.5)))
    }
}

struct KindBadge: View {
    let agent: Agent
    var color: Color {
        switch agent.kind {
        case "omp": return .purple
        case "claude": return .orange
        case "codex": return .teal
        default: return .blue
        }
    }
    var body: some View {
        Text(agent.name).font(.caption.weight(.semibold)).padding(.horizontal, 7).padding(.vertical, 2)
            .background(Capsule().fill(color.opacity(0.2))).foregroundStyle(color)
    }
}

struct ActivityLine: View {
    let a: Activity
    var body: some View {
        HStack(spacing: 6) {
            if a.isRunning {
                ProgressView().controlSize(.small)
                Text("\(verb) \(a.scriptName)…").fontWeight(.medium)
            } else {
                icon
                Text(a.scriptName).fontWeight(.medium)
                Text(detail).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer(minLength: 4)
            Text(ago(a.lastTime)).font(.caption).foregroundStyle(.tertiary)
        }
        .font(.callout)
        .help(a.error ?? a.script ?? "")
    }

    var verb: String {
        switch a.cmd {
        case "build": return "Building"
        case "view": return "Rendering"
        case "snap": return "Snapshotting"
        case "restore": return "Restoring"
        default: return a.cmd
        }
    }

    var icon: some View {
        let (name, color): (String, Color) =
            a.state == "running" ? ("xmark.octagon.fill", .red)  // record says running but process is gone
            : a.ok == false ? ("exclamationmark.triangle.fill", .red)
            : (a.warnings ?? 0) + (a.failed ?? 0) > 0 ? ("exclamationmark.circle.fill", .orange)
            : ("checkmark.circle.fill", .green)
        return Image(systemName: name).foregroundStyle(color)
    }

    var detail: String {
        if a.state == "running" { return "· \(a.cmd) stopped" }
        if a.ok == false { return "· " + (a.error.map { Scanner.clean($0) } ?? "error") }
        switch a.cmd {
        case "build":
            var s = "· \(a.status ?? "built")"
            if let p = a.parts { s += " · \(p) parts" }
            if let t = a.tris { s += " · \(t.formatted()) tris" }
            return s
        case "view": return "· rendered close-up"
        default: return "· \(a.cmd)"
        }
    }
}

struct ActivityButtons: View {
    let a: Activity
    var body: some View {
        HStack(spacing: 8) {
            if let r = a.report { Button("Report") { open(r) } }
            if let s = a.sheet { Button("Sheet") { open(s) } }
            if let out = a.out, FileManager.default.fileExists(atPath: out + "/model.glb") {
                Button("3D Model") { open(out + "/model.glb") }
            }
            if let s = a.script { Button("Script") { reveal(s) } }
        }
        .buttonStyle(.link).font(.caption)
    }
}

struct AgentCard: View {
    @EnvironmentObject var store: Store
    let agent: Agent

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    KindBadge(agent: agent)
                    Text(agent.project).font(.headline)
                    Spacer()
                    Text(verbatim: "pid \(agent.pid) · up \(agent.uptime)").font(.caption).foregroundStyle(.tertiary)
                }
                Text(agent.title ?? "No session title").font(.body)
                    .foregroundStyle(agent.title == nil ? .secondary : .primary).lineLimit(2)
                if let cwd = agent.cwd {
                    Text(cwd.replacingOccurrences(of: HOME, with: "~")).font(.caption).foregroundStyle(.secondary)
                        .lineLimit(1).truncationMode(.middle)
                }
                Divider().padding(.vertical, 2)
                if let a = agent.latest {
                    ActivityLine(a: a)
                    ActivityButtons(a: a)
                    let scripts = Set(agent.activity.compactMap(\.script))
                    if scripts.count > 1 {
                        Text("\(scripts.count) models: " + scripts.map { ($0 as NSString).lastPathComponent }.sorted()
                            .joined(separator: ", "))
                            .font(.caption).foregroundStyle(.secondary).lineLimit(2)
                    }
                } else {
                    Label("Not using modelz", systemImage: "cube.transparent").font(.callout).foregroundStyle(.tertiary)
                }
            }
            if let path = agent.latest?.sheet, let img = store.image(path) {
                Image(nsImage: img).resizable().aspectRatio(contentMode: .fit).frame(width: 220)
                    .background(Color.white).clipShape(RoundedRectangle(cornerRadius: 6))
                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
                    .onTapGesture { open(path) }.help("Open sheet.png")
            }
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 12).fill(.background.secondary))
        .overlay(RoundedRectangle(cornerRadius: 12)
            .stroke(agent.modelingNow ? Color.accentColor.opacity(0.6) : Color.secondary.opacity(0.15)))
    }
}

struct ContentView: View {
    @EnvironmentObject var store: Store

    var body: some View {
        let agents = store.snap.agents
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 12) {
                    StatTile(value: agents.count, label: agents.count == 1 ? "agent running" : "agents running",
                             tint: .primary)
                    StatTile(value: agents.filter(\.modelingNow).count, label: "modeling now", tint: .accentColor)
                    StatTile(value: agents.filter { $0.latest?.isRunning == true }.count, label: "building right now",
                             tint: .orange)
                }
                if !agents.isEmpty {
                    let counts = Dictionary(grouping: agents, by: \.name).map { "\($0.value.count) \($0.key)" }.sorted()
                    Text(counts.joined(separator: " · ")).font(.callout).foregroundStyle(.secondary)
                }
                if store.scanned && agents.isEmpty {
                    VStack(spacing: 8) {
                        Image(systemName: "moon.zzz").font(.largeTitle).foregroundStyle(.tertiary)
                        Text("No coding agents running").foregroundStyle(.secondary)
                    }.frame(maxWidth: .infinity).padding(40)
                }
                ForEach(agents) { AgentCard(agent: $0) }
                if !store.snap.past.isEmpty {
                    Text("Earlier (last 24 hours)").font(.title3.weight(.semibold)).padding(.top, 8)
                    ForEach(store.snap.past) { g in
                        DisclosureGroup {
                            VStack(alignment: .leading, spacing: 6) {
                                ForEach(g.activity.prefix(20)) { a in
                                    ActivityLine(a: a)
                                    ActivityButtons(a: a)
                                }
                            }.padding(.top, 4)
                        } label: {
                            HStack {
                                Text(g.title).lineLimit(1)
                                Text("\(g.activity.count) commands").foregroundStyle(.secondary)
                            }
                        }
                    }
                }
            }
            .padding(18)
        }
        .toolbar {
            if Store.bundledModelz != nil {
                ToolbarItem {
                    Button { store.pickAndBuild() } label: {
                        if store.building { ProgressView().controlSize(.small) } else { Label("Build Script…", systemImage: "hammer") }
                    }
                    .help("Build a modelz script with the bundled modelz")
                    .disabled(store.building)
                }
            }
        }
        .sheet(item: $store.buildOutput) { out in
            VStack(alignment: .leading, spacing: 10) {
                Text(out.script).font(.headline)
                if let s = out.sheet, let img = store.image(s) {
                    Image(nsImage: img).resizable().aspectRatio(contentMode: .fit).frame(maxHeight: 320)
                        .background(Color.white)
                }
                ScrollView { Text(out.report).font(.system(.caption, design: .monospaced)).textSelection(.enabled) }
                HStack { Spacer(); Button("Close") { store.buildOutput = nil }.keyboardShortcut(.defaultAction) }
            }
            .padding(16).frame(width: 760, height: 640)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
struct ModelzApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var store = Store()

    var body: some Scene {
        Window("Modelz", id: "main") {
            ContentView().environmentObject(store).frame(minWidth: 680, minHeight: 460)
        }
        .defaultSize(width: 860, height: 640)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Build Script…") { store.pickAndBuild() }.keyboardShortcut("b")
                    .disabled(Store.bundledModelz == nil)
            }
            CommandGroup(after: .appSettings) {
                Button("Install Command Line Tool…") { store.installCLI() }.disabled(Store.bundledModelz == nil)
            }
            CommandGroup(after: .toolbar) {
                Button("Refresh") { store.refresh() }.keyboardShortcut("r")
            }
        }
    }
}
