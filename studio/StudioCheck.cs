using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Input;
using Avalonia.Threading;
using Avalonia.VisualTree;
namespace BardStudio;

static class StudioCheck
{
    public static void Run(MainWindow w, bool generate)
    {
        static void Check(bool condition, string label) { if (!condition) throw new InvalidOperationException(label); }
        static void Pump() => Dispatcher.UIThread.RunJobs();
        void Press(Point p) { w.MouseDown(p, MouseButton.Left); Pump(); }
        void Release(Point p) { w.MouseUp(p, MouseButton.Left); Pump(); }
        void Click(Point p) { Press(p); Release(p); }
        void Capture(string name)
        {
            Thread.Sleep(180); Pump();
            using var shot = w.CaptureRenderedFrame()!;
            shot.Save(Path.Combine(Backend.Root, "runs", "studio-check", name + ".png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        }
        var session = w.session;
        var r = new Recipe(0, 122, 2, 2, 96, 1, 60, 50).Parse("Драм-н-бейс в фа-диез миноре, 174 BPM, 64 такта, свинг 56%, сид 31");
        Check(r == new Recipe(3, 174, 6, 0, 64, 31, 60, 56), r.ToString());
        Check(r.Parse("Дип хаус, ля мажор, 3 минуты").Bars == 92, "Duration");
        string[] prompts = ["дабстеп", "бро степ", "бразильский фонк", "риддим", "мелодичный дабстеп", "трэп", "дарк трэп", "хард трэп", "трэп метал"];
        for (int i = 0; i < prompts.Length; i++)
        {
            var parsed = r.Parse(prompts[i]);
            Check(parsed.Genre == 5 + i && parsed.Tempo == Recipe.Tempos[5 + i] && parsed.Mode == 0 && r.Parse(Recipe.Labels[5 + i]).Genre == 5 + i, "Genre " + i);
        }
        Check(r.Parse("Melodic Dubstep 151 BPM").Tempo == 151, "Tempo override");
        try { r.Parse("дабстеп или техно"); throw new InvalidOperationException("Ambiguous genre"); } catch (ArgumentException) { }
        var shape = StudioSession.Shape([new(0, .1), new(7680, .9)], 1920, 3840, 7680, .4, 2, 480, .2, .8);
        Check(shape.First().Value == .1 && shape.Last().Value == .9 && shape.Single(k => k.Tick == 2160).Value == .8 && shape.Single(k => k.Tick == 3840).Value == .5, "Automation boundaries");
        var song = session.Song;
        var dir = Path.Combine(Backend.Root, "runs", "studio-check");
        Directory.CreateDirectory(dir);
        var bassFixture = Path.Combine(Backend.Root, "runs", "bass29first", "track.bard");
        if (File.Exists(bassFixture))
        {
            var demo = Song.Load(bassFixture);
            Check(demo.StudioMix[5].Instrument == "growl" && demo.Tracks[5].Curves.ContainsKey("motion") && demo.StudioMix[1].Sample?.OneShot == true && demo.StudioMix[1].Level > 0, "Neural bass import");
            demo.Save(Path.Combine(dir, "bass-roundtrip.bard"));
            Check(Song.Load(Path.Combine(dir, "bass-roundtrip.bard")).StudioMix[2].Sample!.Pcm.SequenceEqual(demo.StudioMix[2].Sample!.Pcm), "Kit roundtrip");
        }
        var patch35 = Path.Combine(Backend.Root, "runs", "demo35", "auto", "track.bard");
        if (File.Exists(patch35))
        {
            var input35 = Song.Load(patch35);
            var saved35 = Path.Combine(dir, "synth35.bard");
            input35.Save(saved35);
            var check35 = Song.Load(saved35);
            Check(check35.StudioMix[5].Instrument == "neural" && new[] { "duck", "release", "motion", "drive", "cutoff", "morph", "fm", "lfo" }.All(k => check35.Tracks[5].Curves[k].SequenceEqual(input35.Tracks[5].Curves[k])), "Synth 3.5 roundtrip");
        }
        if (Environment.GetCommandLineArgs().Contains("--director40-check"))
        {
            var path = Path.Combine(dir, "production40-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(path);
            File.Copy(Path.Combine(Backend.Root, "runs", "demo39", "dialog", "track.bard"), Path.Combine(path, "track.bard"));
            var task = w.DirectProduction(path, CancellationToken.None); Wait(task);
            var result = task.Result;
            Check(result.Changes.Length > 0 && result.After > result.Before, "Auto Director");
            File.WriteAllText(Path.Combine(dir, "auto40.txt"), $"{result.Before} -> {result.After}");
            return;
        }
        if (Environment.GetCommandLineArgs().Contains("--mix-midi-check"))
        {
            foreach (var mode in new[] { "dialog", "pulse", "flight" })
            {
                var folder = Path.Combine(Backend.Root, "runs", "demo40", mode);
                Midi.Save(Song.Load(Path.Combine(folder, "track.bard")), Path.Combine(folder, "track.mid"), null, true);
            }
            return;
        }
        var track48 = Path.Combine(Backend.Root, "runs", "audio48", "trap", "48", "track.bard");
        if (File.Exists(track48))
        {
            var test48 = Song.Load(track48);
            var saved48 = Path.Combine(dir, "sample48.bard");
            test48.Save(saved48);
            var copy48 = Song.Load(saved48);
            Check(copy48.Tracks[4].Curves.ContainsKey("reverse48") && copy48.Tracks[5].Curves.ContainsKey("sub48") && copy48.StudioMix[1].Sample!.Pcm.SequenceEqual(test48.StudioMix[1].Sample!.Pcm), "Sample 48 roundtrip");
        }
        var track47 = Path.Combine(Backend.Root, "runs", "audio47", "dark-trap", "47", "track.bard");
        if (File.Exists(track47))
        {
            var song47 = Song.Load(track47);
            var saved47 = Path.Combine(dir, "melody47.bard");
            song47.Save(saved47);
            var loaded47 = Song.Load(saved47);
            Check(loaded47.Tracks[8].Curves["bell47"].Length == 64 && loaded47.Tracks[8].Curves["grit47"].Length == 64 && loaded47.Tracks[5].Curves["edge47"].Length == 64, "Melody and Sound automation");
        }
        var probe44 = Path.Combine(Backend.Root, "runs", "training", "final45", "projects", "hard-trap.wav", "track.bard");
        if (!File.Exists(probe44))
        {
            probe44 = Path.Combine(dir, "import44.bard");
            var basic = Song.Blank();
            (basic with { Tracks = [basic.Tracks[0], .. new[] { "Kick", "Snare", "Hi-Hat", "Bass", "Lead", "Chords" }.Select((name, index) => basic.Tracks[1] with { Name = name, Notes = [new Tone(0, 480, 36 + index, 80, index < 3 ? 9 : 1)] })] }).Save(probe44);
        }
        {
            var stems = Song.Load(probe44);
            var pick = MainWindow.StemSelection(stems, [1, 4]);
            Check(pick.Tracks.Count == 3 && pick.Tracks[2] == stems.Tracks[4] && pick.Tempo == stems.Tempo, "Stem selection");
            var modal44 = w.ImportStemProject(probe44); Pump();
            using (var frame = w.StemWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "stem45.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            var checks = w.StemWindow!.GetVisualDescendants().OfType<CheckBox>().ToList();
            var confirm = w.StemWindow!.GetVisualDescendants().OfType<Button>().First(button => button.Content?.ToString() == "Открыть партии");
            foreach (var check in checks) check.IsChecked = false;
            Pump(); Check(!confirm.IsEnabled, "Cannot load empty stem set");
            checks[0].IsChecked = true; Pump(); Check(confirm.IsEnabled, "Select individual stem");
            w.StemWindow!.Close(false); Pump(); Check(modal44.IsCompletedSuccessfully, "Stem dialog");
        }
        var audioOptions = w.TranscriptionOptions("Dark Trap · 132 BPM.wav"); Pump();
        using (var frame = w.TranscriptionWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "transcribe43.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.TranscriptionWindow!.Close(false); Pump(); Check(audioOptions.IsCompleted, "Audio options");
        var sampleTask = w.BassDesigner(11); Pump();
        w.SynthTabs!.SelectedIndex = 3; Pump();
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "samples48.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.SynthTabs.SelectedIndex = 7; Pump();
        Check(w.BassWindow!.GetVisualDescendants().OfType<Button>().Any(b => b.Content?.ToString() == "Открыть пресет"), "Instrument controls");
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "designer53.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.SynthTabs.SelectedIndex = 8; Pump();
        Check(w.BassWindow!.GetVisualDescendants().OfType<Button>().Any(b => b.Content?.ToString() == "Загрузить профиль"), "Sound Lab");
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "lab54.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.SynthTabs.SelectedIndex = 9; Pump();
        Check(w.BassWindow!.GetVisualDescendants().OfType<Button>().Any(b => b.Content?.ToString() == "Открыть банк"), "Performance bank");
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "realism55.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.SynthTabs.SelectedIndex = 10; Pump();
        Check(w.BassWindow!.GetVisualDescendants().OfType<Button>().Any(b => b.Content?.ToString() == "Профиль MIDI"), "Harmony profile");
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "harmony56.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.SynthTabs.SelectedIndex = 6; Pump();
        Check(w.BassWindow!.GetVisualDescendants().OfType<Button>().Any(b => b.Content?.ToString() == "Профиль тембров"), "Timbre controls");
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "timbre52.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.SynthTabs.SelectedIndex = 5; Pump();
        Check(w.BassWindow!.GetVisualDescendants().OfType<Button>().Any(b => b.Content?.ToString() == "Профиль грува"), "Groove controls");
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "groove51.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.SynthTabs.SelectedIndex = 4; Pump();
        Check(w.BassWindow!.GetVisualDescendants().OfType<Button>().Any(b => b.Content?.ToString() == "Профиль баса"), "Bass controls");
        Check(w.BassWindow!.GetVisualDescendants().OfType<Button>().Any(b => b.Content?.ToString() == "Профиль фраз"), "Evolution controls");
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "evolution49.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.BassWindow!.Close(); Pump(); Check(sampleTask.IsCompleted, "Sample settings");
        var bassTask = w.BassDesigner(6); Pump();
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "sound37.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.SynthTabs!.SelectedIndex = 1; Pump();
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "synth38.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.SynthTabs!.SelectedIndex = 2; Pump();
        using (var frame = w.BassWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "expression39.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        var demo39 = Path.Combine(Backend.Root, "runs", "demo39", "dialog", "track.bard");
        if (File.Exists(demo39)) Midi.Save(Song.Load(demo39), Path.Combine(dir, "expression39.mid"));
        w.BassWindow!.Close(); Pump(); Check(bassTask.IsCompleted, "Bass Designer");
        w.SetView(2); Pump();
        var shapeTask = w.AutomationShape(); Pump();
        using (var frame = w.ShapeWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "shape29.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        w.ShapeWindow!.Close(false); Pump(); w.SetView(0); Pump();
        if (Environment.GetCommandLineArgs().Contains("--learning-check"))
        {
            var probe = Song.Load(Path.Combine(dir, "generated.bard"));
            var bank = new ProductionProfile(1, 100, new());
            var report = new List<object>();
            var path = Path.Combine(dir, "capacity.bardmix");
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int j = 0; j < 100000; j++)
            {
                int t = 1 + j % 11;
                var key = Recipe.Genres[j / 11 % 5];
                if (!bank.Styles.TryGetValue(key, out var g)) bank.Styles[key] = g = new();
                if (!g.TryGetValue(t, out var model)) g[t] = model = new();
                probe.StudioMix[t] = new(60 + j % 20, 10 + j % 50, 10 + j % 30, Low: -3, Mid: 1, High: 2, Compression: 20 + j % 45);
                model.Train(probe, t, ChannelStyle.Values(new()));
                if (j + 1 is 55 or 10000 or 100000)
                {
                    sw.Stop(); bank.Save(path);
                    var test = System.Diagnostics.Stopwatch.StartNew();
                    for (int k = 0; k < 100; k++) ProductionProfile.Read(path).Apply(probe, k % 5);
                    test.Stop();
                    report.Add(new { updates = j + 1, bytes = new FileInfo(path).Length, readAndApplyMs = test.Elapsed.TotalMilliseconds / 100, trainingMs = sw.Elapsed.TotalMilliseconds });
                    sw.Start();
                }
            }
            File.WriteAllText(Path.Combine(dir, "capacity.json"), System.Text.Json.JsonSerializer.Serialize(report));
        }
        bool vst = Environment.GetCommandLineArgs().Contains("--vst-check");
        if (vst)
        {
            var basePath = Path.Combine(Backend.Root, "runs", "plugins");
            var rack = session.Rack(8);
            rack.Add(new PluginSlot(Path.Combine(basePath, "mda-vst3.vst3"), true, new()) { Name = "mda DX10" });
            rack.Add(new PluginSlot(Path.Combine(basePath, "again-sample-accurate.vst3"), false, new() { { "gain", 0 } }) { Name = "AGain Sample Accurate", Values = new() { { "gain", .55 } } });
            session.StoreRack(8);
            var route = Path.Combine(dir, "routing.bard"); song.Save(route);
            var opened = new StudioSession(); opened.Open(Song.Load(route));
            Check(opened.Rack(8).Count == 2 && opened.Rack(8).All(x => !x.Connected) && opened.Rack(8)[1].Values["gain"] == .55, "Safe plugin recall");
            session.MarkSaved();
        }
        Click(new Point(158, 93));
        Capture("library");
        if (!vst)
        {
            Click(new Point(85, 269));
            Check(session.Mix(8).Instrument == "keys", "Preset click");
            session.MarkSaved();
        }
        Click(new Point(75, 93));
        Click(new Point(1102, 87)); Capture("clips");
        session.Split(42);
        Check(session.Region(41) == (40, 42), "Split");
        session.Join(40); Check(session.Region(41) == (40, 44), "Join");
        session.History(true); session.History(true);
        Check(session.Region(41) == (40, 44) && !session.Dirty, "Undo split");
        Click(new Point(1194, 88));
        Capture("curve-empty");
        foreach (var xy in new[] { new Point(350, 732), new Point(560, 615), new Point(790, 663), new Point(920, 597), new Point(1180, 727), new Point(1354, 620) }) Click(xy);
        Check(session.Part.Curves["level"].Length == 6, "Envelope points");
        Capture("automation");
        w.Width = 1070; w.Height = 700; Capture("automation-small");
        Click(new Point(793, 87)); Capture("clips-small");
        w.Width = 1376; w.Height = 872; Pump(); using (var layout = w.CaptureRenderedFrame()) { }
        Click(new Point(1034, 86));
        for (int i = 0; i < 6; i++) session.History(true);
        song = session.Song;
        var marks = song.Markers().ToArray();
        Press(new Point(515, 123));
        var boundary = new Point(645, 123);
        w.MouseMove(boundary, RawInputModifiers.LeftMouseButton); Pump();
        using (var drag = w.CaptureRenderedFrame()!) drag.Save(Path.Combine(dir, "drag.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        Release(boundary);
        Check(session.Song.Markers().First().Label == marks[1].Label && session.Song.Markers().ElementAt(1).Label == marks[0].Label, "Section drag");
        Check(session.Song.End == song.End && session.Dirty, "Length after move");
        for (int i = 1; i < song.Tracks.Count; i++)
        {
            Check(session.Song.Tracks[i].Notes.Sum(n => n.End - n.Start) == song.Tracks[i].Notes.Sum(n => n.End - n.Start), "Missing note duration");
        }
        session.Song.Save(Path.Combine(dir, "moved.bard"));
        session.History(true); Check(session.Song.Markers().SequenceEqual(marks) && !session.Dirty, "Undo section");
        session.History(false); Check(session.Song.Markers().First().Label == marks[1].Label, "Redo section");
        session.History(true);
        session.Choose(8, 40 * song.Bar);
        song = session.Song;
        Click(new Point(345, 444));
        Check(session.Part.Role == "counter", "Track selection");
        void Wait(Task task)
        {
            var start = DateTime.UtcNow;
            while (!task.IsCompleted && (DateTime.UtcNow - start).TotalSeconds < 120) { Thread.Sleep(40); Pump(); }
            Check(task.IsCompleted, "Timeout");
            task.GetAwaiter().GetResult();
        }
        if (Environment.GetCommandLineArgs().Contains("--reference-check"))
        {
            var refRoot = Path.Combine(Backend.Root, "runs", "ref31-corpus");
            w.refInputs = [new(Path.Combine(refRoot, "dubstep.wav"), 65, "bass"), new(Path.Combine(refRoot, "melodic-dubstep.wav"), 75, "pad"), new(Path.Combine(refRoot, "brostep.wav"), 80, "drums"), new(Path.Combine(refRoot, "riddim-dubstep.wav"), 90, "form")];
            bool stems = Environment.GetCommandLineArgs().Contains("--stems-check");
            if (stems) w.refInputs = [new(Path.Combine(Backend.Root, "runs", "demo34", "profile.bardref"), 100)];
            var window = w.References(); Pump();
            w.RefAnalyze!.RaiseEvent(new Avalonia.Interactivity.RoutedEventArgs(Avalonia.Controls.Button.ClickEvent)); Wait(w.RefTask!); Pump();
            using (var frame = w.RefWindow!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, stems ? "reference34.png" : "reference32.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            Check(w.RefUse!.IsEnabled, "Reference analysis");
            var choices = w.RefWindow!.GetVisualDescendants().OfType<Avalonia.Controls.CheckBox>().ToList();
            Check(choices.Count == 3 && choices.All(x => x.IsEnabled), "Detection options");
            foreach (var choice in choices) choice.IsChecked = true;
            Pump();
            w.RefUse.RaiseEvent(new Avalonia.Interactivity.RoutedEventArgs(Avalonia.Controls.Button.ClickEvent)); Wait(window);
            Check(File.Exists(w.refPath), "Reference profile");
            Check(w.Read().Tempo == 145 && w.Read().Key == 2 && w.Read().Mode == 0 && w.GenerationArgs(w.Read(), dir).Contains("--ref-harmony"), "Applied references");
            File.Copy(w.refPath!, Path.Combine(dir, stems ? "combined34.bardref" : "combined.bardref"), true);
            File.WriteAllText(Path.Combine(dir, "reference31.txt"), "Reference analysis OK"); return;
        }
        if (Environment.GetCommandLineArgs().Contains("--producer-check"))
        {
            session.Open(Song.Load(bassFixture));
            session.Song.Pinned.Add(1);
            session.SetMix(5, session.Mix(5) with { Level = 115, Low = 10 });
            session.MarkSaved();
            var original = session.Song.Tracks.ToArray();
            var mix = session.Song.StudioMix.ToArray();
            var window = w.OpenProduction(); Pump();
            w.RunAnalysis!.RaiseEvent(new Avalonia.Interactivity.RoutedEventArgs(Avalonia.Controls.Button.ClickEvent)); Pump();
            Wait(w.AnalysisTask!); Pump();
            using (var frame = w.AudioDialog!.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "director40.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            Check(w.LastReview is { Changes.Length: > 0 } && w.LastReview.Changes.All(c => c.Index != 1), "Producer report");
            w.ApplyAnalysis!.RaiseEvent(new Avalonia.Interactivity.RoutedEventArgs(Avalonia.Controls.Button.ClickEvent)); Wait(window);
            Check(session.Dirty && session.CanUndo, "Producer apply");
            session.Song.Save(Path.Combine(dir, "produced30.bard"));
            session.History(true);
            Check(session.Song.Tracks.SequenceEqual(original) && session.Song.StudioMix.SequenceEqual(mix) && !session.Dirty, "Producer undo");
            session.History(false);
            Check(session.Dirty, "Producer redo");
            File.WriteAllText(Path.Combine(dir, "producer30.txt"), "Apply, undo, redo OK"); return;
        }
        if (Environment.GetCommandLineArgs().Contains("--freeze-check") || generate)
        {
            var a = new Adaptive();
            Check(Adaptive.Hardware(4, 16L << 30) == "eco" && Adaptive.Hardware(16, 32L << 30) == "fast" && Adaptive.Hardware(8, 8L << 30) == "balanced", "CPU tiers");
            Check(a.Observe(30, 1) && Adaptive.Resolve("auto") == "eco" && Adaptive.Resolve("fast") == "fast", "Adaptive backoff");
            for (int step = 0; step < 120; step++) a.Observe(20, 1);
            Check(!Adaptive.Protected, "Adaptive recovery");
            Wait(w.Calibrate(true));
            var diag = w.DiagnosticText();
            Check(!diag.Contains(Backend.Root) && diag.Contains("P95"), "Diagnostics");
            File.WriteAllText(Path.Combine(dir, "diagnostics36.txt"), diag);
            Check(Adaptive.P95 > 0, "Benchmark");
            var oldCursor = session.Cursor; var meter = new Player();
            if (Environment.GetCommandLineArgs().Contains("--audio-check"))
            {
                try
                {
                    meter.Start(session, false, true);
                    var endAt = DateTime.UtcNow.AddSeconds(12);
                    while (DateTime.UtcNow < endAt && meter.Playing && session.Loads.Count == 0) { Thread.Sleep(35); meter.Tick(session); }
                    Check(session.Loads.ContainsKey(8) && session.Loads[8].Load > 0, "Profile " + meter.Error);
                    if (vst) Check(session.Loads[8].Plugins.Count == 2, "Per-plugin timing");
                    File.WriteAllText(Path.Combine(dir, "loads27.json"), System.Text.Json.JsonSerializer.Serialize(session.Loads));
                }
                finally { meter.Stop(); session.Cursor = oldCursor; }
            }
            var sandbox = Path.Combine(MainWindow.UserHome, "storage-probe");
            Directory.CreateDirectory(sandbox);
            var example = Path.Combine(sandbox, "Тестовый проект.bard");
            var exampleSong = session.Song with { StudioMix = new(session.Song.StudioMix) };
            exampleSong.StudioMix[2] = new(Sample: new("Hit", 1, [1, 2, 3, 4], 60));
            exampleSong.Save(example);
            File.Copy(example, Path.Combine(sandbox, "Копия.bard"));
            var listing = StorageScan.Find([sandbox], CancellationToken.None);
            Check(listing.Projects.Count == 2 && listing.Duplicates.Count(x => x.Type == "Проект") == 2 && listing.Duplicates.Count(x => x.Type == "Семпл") >= 2, "Duplicate projects and PCM");
            var archive = ProjectArchive.Pack(example, sandbox);
            var recovered = ProjectArchive.Restore(archive, sandbox);
            Check(StorageScan.Digest(recovered) == StorageScan.Digest(example), "Archive equality");
            var corrupt = Path.Combine(sandbox, "broken.bardzip"); File.Copy(archive, corrupt);
            using (var z = System.IO.Compression.ZipFile.Open(corrupt, System.IO.Compression.ZipArchiveMode.Update))
            {
                z.GetEntry("sha256")!.Delete();
                using var writer = new StreamWriter(z.CreateEntry("sha256").Open());
                writer.Write(new string('0', 64));
            }
            try { ProjectArchive.Restore(corrupt, sandbox); Check(false, "Archive verification"); } catch (InvalidDataException) { }
            Check(Directory.GetFiles(sandbox, "*.bard").Length == 3, "Corrupt archive left output");
            var storageTask = w.StorageDialog(sandbox);
            for (int spin = 0; spin < 100 && w.OwnedWindows.Count == 0; spin++) { Thread.Sleep(20); Pump(); }
            var browser = w.OwnedWindows.Single(); Pump();
            using (var shot = browser.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "storage27.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            browser.Close(); Wait(storageTask);
            var original = session.Mix(8);
            var count = session.Song.Tracks[8].Notes.Count;
            var dialog = w.PerformanceDialog(); Pump(); for (int spin = 0; spin < 15; spin++) { Thread.Sleep(25); Pump(); }
            var win = w.OwnedWindows.Single();
            using (var shot = win.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "performance27.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            win.Close(); Wait(dialog);
            var stem = w.Cache.Freeze(session, 8, 512, CancellationToken.None); Wait(stem);
            Check(!stem.Result && session.Frozen.ContainsKey(8), "Freeze audio");
            var bytes = AudioCache.Estimate(session.Song);
            Check(bytes == w.Cache.Trim(session, 0), "Protect active stem");
            var cacheFolder = Path.GetDirectoryName(session.Frozen[8].Path)!;
            var evict = Path.Combine(cacheFolder, new string('A', 64) + ".f32");
            var keep = Path.Combine(cacheFolder, "recording.wav");
            File.WriteAllBytes(evict, [0]); File.WriteAllBytes(keep, [1]);
            Check(w.Cache.Trim(session, bytes) == bytes && !File.Exists(evict) && File.Exists(keep), "Safe eviction");
            session.SetMix(8, original with { Level = 79, Pan = 28 });
            Check(!session.ValidateFrozen(true), "Fader thawed audio");
            session.SetMix(8, original with { Echo = original.Echo == 0 ? 20 : 0 });
            Check(session.ValidateFrozen(), "Effect did not thaw audio");
            session.SetMix(8, original);
            var reuse = w.Cache.Freeze(session, 8, 512, CancellationToken.None); Wait(reuse);
            Check(reuse.Result && session.Song.Tracks[8].Notes.Count == count, "Cache hit");
            var probeSession = new StudioSession(); probeSession.Open(session.Song with { Tracks = session.Song.Tracks.Select(t => t with { Notes = [.. t.Notes] }).ToList() });
            probeSession.Frozen[8] = session.Frozen[8];
            probeSession.Choose(8, 0);
            var firstTone = probeSession.Part.Notes.First();
            probeSession.Change(firstTone, null);
            Check(probeSession.ValidateFrozen(true), "Note edit did not thaw");
            session.Frozen.Clear();
            Check(w.Cache.Trim(session, 0) == 0, "Clear unused cache");
        }
        w.KeyPressQwerty(PhysicalKey.F1, RawInputModifiers.None); Pump();
        var help = w.OwnedWindows.OfType<MainWindow.HelpCenter>().Single();
        using (var shot = help.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "help.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        help.Query.Text = "bardstyle"; Pump(); Check(help.Results == 1, "Help search");
        help.Close(); Pump();
        if (generate)
        {
            int oldIndex = session.Index;
            var point = new Point(895, 382);
            w.MouseDown(new Point(866, 382), MouseButton.Left, RawInputModifiers.Shift); Pump();
            w.MouseMove(point, RawInputModifiers.LeftMouseButton | RawInputModifiers.Shift); Release(point); Pump();
            var pilot = w.ActivePilot ?? throw new InvalidOperationException("Copilot selection");
            pilot.Silent = true;
            var prefs = Path.Combine(dir, Guid.NewGuid() + ".json");
            pilot.taste = new Taste(prefs); pilot.remember.IsChecked = true;
            var analyze = pilot.Analyze(true);
            for (int j = 0; j < 400 && pilot.ReviewWindow == null && !analyze.IsCompleted; j++) { Thread.Sleep(30); Pump(); }
            Pump();
            var review = pilot.ReviewWindow ?? throw new InvalidOperationException(pilot.Status);
            using (var frame = review.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "review.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            var transition = pilot.Analysis!.Transitions!.First();
            using (var frame = review.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "producer.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            pilot.SelectTransition(transition); Wait(analyze); Pump();
            for (int j = 0; j < 500 && pilot.Busy; j++) { Thread.Sleep(30); Pump(); }
            var production = pilot.Result ?? throw new InvalidOperationException(pilot.Status);
            Check(production.Choices.Count == 4 && production.Choices.All(x => x.Tracks[8] == session.Song.Tracks[8]), "Producer alternatives");
            using (var frame = pilot.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "before-after.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            for (int j = 0; j < 4; j++) production.Choices[j].Save(Path.Combine(dir, $"producer-{j}.bard"));
            var snapshotBefore = session.Song.Tracks;
            production.Accept(1); session.History(true);
            Check(snapshotBefore.SequenceEqual(session.Song.Tracks), "Producer undo");
            var gap = pilot.Analysis!.Gaps.First();
            pilot.SelectFinding(gap); Wait(analyze); Pump();
            Wait(pilot.Generate()); Pump();
            var fill = pilot.Result ?? throw new InvalidOperationException(pilot.Status);
            Check(fill.Notes[0].Length == 0 && fill.Notes[1].Length > 0, "Gap");
            using (var frame = pilot.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "fill.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            var prior = session.Song;
            for (int k = 0; k < fill.Choices.Count; k++) fill.Choices[k].Save(Path.Combine(dir, $"fill-{k}.bard"));
            fill.Accept(1);
            Check(prior.Tracks[gap.Index].Notes.All(session.Song.Tracks[gap.Index].Notes.Contains), "Keep notes");
            session.History(true); session.Choose(8, 28 * song.Bar);
            pilot.SelectFinding(new Finding(8, 1, 29, 32, "")); Pump();
            pilot.musician.IsChecked = true; Pump();
            Wait(pilot.Generate()); Pump();
            var takes = pilot.Result ?? throw new InvalidOperationException(pilot.Status);
            Check(takes.Choices.Count == 4 && takes.Targets.SequenceEqual(new[] { 8 }) && takes.Choices[1].Tracks[5] == session.Song.Tracks[5], "Session takes");
            using (var frame = pilot.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "session.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            pilot.ensemble.IsChecked = true; Pump();
            Wait(pilot.Generate()); Pump();
            var group = pilot.Result ?? throw new InvalidOperationException(pilot.Status);
            Check(group.Targets.Length == 3 && group.Audition(1, true).Audible(8) && group.Choices.All(x => x.Tracks[8] == session.Song.Tracks[8]), "Ensemble anchor");
            using (var frame = pilot.CaptureRenderedFrame()!) frame.Save(Path.Combine(dir, "ensemble.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            pilot.ensemble.IsChecked = false;
            pilot.musician.IsChecked = false; Pump();
            pilot.request.Text = "Развей тему перед дропом, бас чуть плотнее, а бочку мощнее"; Pump();
            Check(pilot.first.Text == "29" && pilot.last.Text == "32" && session.Index == 8, $"Range {pilot.first.Text} {pilot.last.Text} {session.Index}");
            var original = session.Part.Notes.ToArray();
            Wait(pilot.Generate()); Pump();
            var result = pilot.Result ?? throw new InvalidOperationException(pilot.Status);
            Check(result.Targets.Order().SequenceEqual(new[] { 1, 5, 8 }) && result.Audition(1, true).Audible(5) && !result.Audition(1, true).Audible(2), "Group");
            var snapshot = session.Song;
            Check(result.Choices.Count == 4 && result.Response.Neural, "Choices");
            using (var shot = pilot.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "copilot.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            for (int k = 0; k < result.Choices.Count; k++) result.Choices[k].Save(Path.Combine(dir, $"choice-{k}.bard"));
            if (Environment.GetCommandLineArgs().Contains("--audio-check"))
            {
                foreach (int k in new[] { 1, 2, 0, 3 })
                {
                    pilot.KeyPressQwerty(Enum.Parse<PhysicalKey>("Digit" + k), RawInputModifiers.None); Pump();
                    for (int j = 0; j < 250 && (pilot.PreviewPosition <= result.First + 200 || pilot.Peak == 0); j++) { Thread.Sleep(30); Pump(); pilot.Poll(); }
                    Check(pilot.Playing && pilot.Peak > 0 && pilot.PreviewPosition > result.First + 200, pilot.Status);
                    Check(!session.Dirty && session.Part.Notes.SequenceEqual(original), "Preview mutation");
                }
                pilot.Listen(2); pilot.RejectChoice(); pilot.Listen(3);
                pilot.ApplyChoice(); Pump();
                Check(session.Dirty && session.Part.Notes.SequenceEqual(result.Choices[3].Tracks[8].Notes), "Apply choice");
                foreach (var i in Enumerable.Range(1, snapshot.Tracks.Count - 1))
                    Check(result.Targets.Contains(i) != session.Song.Tracks[i].Notes.SequenceEqual(snapshot.Tracks[i].Notes), "Group changes");
                var savedTaste = new Taste(prefs);
                Check(savedTaste.Feedback.Negative == 3 && savedTaste.Feedback.Positive == 3, "Votes");
                var ranked = savedTaste.Feedback.Rank(result.Response);
                Check(ranked.Variants.First() == result.Response.Variants[2] && ranked.Variants.Last() == result.Response.Variants[1], "Ranking");
                Check(savedTaste.Entries.Count == 3, "Memory");
                var recall = Proposal.Generate(session, 8, result.First, result.End, "Бас как обычно", CancellationToken.None, savedTaste);
                Wait(recall); Check(recall.Result.Response.Parts.Single().Summary.Contains("по памяти"), "Recall");
                savedTaste.Feedback.Enable(false);
                savedTaste.Feedback.Vote(result.Response, 1, true);
                Check(!new Taste(prefs).Feedback.Enabled && savedTaste.Feedback.Positive == 3, "Pause feedback");
                savedTaste.Reset(); Check(new Taste(prefs).Feedback.Positive == 0, "Reset votes"); Check(new Taste(prefs).Entries.Count == 0, "Forget");
                session.History(true);
                Check(!session.Dirty && session.Song.Tracks.SequenceEqual(snapshot.Tracks), "Undo group");
            }
            else { pilot.Close(false); Pump(); }
            int count = session.Song.Tracks.Count;
            var counter = Proposal.Generate(session, 8, result.First, result.End, "Добавь контрмелодию", CancellationToken.None);
            Wait(counter); counter.Result.Accept(1);
            Check(session.Song.Tracks.Count == count + 1 && session.Song.Tracks[^1].Role == "counter" && session.Song.Tracks[8].Notes.SequenceEqual(original), "Counter");
            session.History(true);
            Check(!session.Dirty && session.Song.Tracks.Count == count, "Undo counter");
            session.History(false); Check(session.Song.Tracks.Count == count + 1, "Redo counter"); session.History(true);
            session.Choose(oldIndex, 40 * song.Bar); song = session.Song;
        }
        var track = session.Part;
        var n = track.Notes.Count;
        var before = song.Tracks.Select(t => t.Notes.ToArray()).ToArray();
        session.Top = 111;
        var pos = new Point(490, 592);
        Click(pos);
        Check(session.Selected != null && track.Notes.Count == n + 1, "Pencil");
        Press(pos);
        var drop = new Point(522, 623);
        w.MouseMove(drop, RawInputModifiers.LeftMouseButton); Release(drop);
        Check(session.Selected?.Pitch == 108, "Move");
        session.History(true);
        Check(session.Selected?.Pitch == 110, "Undo");
        session.History(false);
        var edited = session.Selected!;
        session.Change(edited, edited with { Velocity = 103, End = edited.End + 120 });
        for (int i = 0; i < song.Tracks.Count; i++)
            if (i != session.Index) Check(song.Tracks[i].Notes.SequenceEqual(before[i]), "Other part changed");

        session.Choose(session.Index, 40 * song.Bar);
        Click(new Point(215, 93));
        using (var screen = w.CaptureRenderedFrame()!) screen.Save(Path.Combine(dir, "mixer.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        Click(new Point(65, 93));
        var file = Path.Combine(dir, "edited.bard");
        song.Save(file);
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(file));
        Check(!doc.RootElement.GetProperty("tracks")[1].TryGetProperty("program", out _), "Computed properties exposed");
        var reopened = Song.Load(file);
        Check(reopened.Tracks[session.Index].Notes.SequenceEqual(track.Notes), "Reopen");
        Midi.Save(reopened, Path.Combine(dir, "edited.mid"));
        var bridgeRoot = Path.Combine(dir, "bridge");
        var bridgeSnapshot = Bridge.Publish(reopened, bridgeRoot);
        Check(Path.GetFileName(bridgeSnapshot) == File.ReadAllText(Path.Combine(bridgeRoot, "current.txt")) &&
            Directory.GetFiles(bridgeSnapshot, "*.mid").Length == 1 + reopened.Tracks.Skip(1).Count(t => t.Notes.Count > 0) &&
            File.ReadAllBytes(Directory.GetFiles(bridgeSnapshot, "00*.mid").Single()).SequenceEqual(File.ReadAllBytes(Path.Combine(dir, "edited.mid"))), "Bridge snapshot");
        Midi.Save(reopened, Path.Combine(dir, "part.mid"), session.Index);
        edited = track.Notes.Single(t => t.Pitch == 108 && t.Velocity == 103); var saved = track.Notes.ToArray();
        session.Selection = [edited, track.Notes.First()];
        session.Copy();
        session.Delete();
        Check(track.Notes.Count == saved.Length - 2, "Group delete");
        session.History(true);
        Check(track.Notes.SequenceEqual(saved), "Group undo");
        session.Selection = [edited];
        session.Copy();
        session.Cursor = 0;
        session.Paste();
        Check(session.Selected?.Start == 0 && track.Notes.Count == saved.Length + 1, "Paste");
        session.History(true);
        session.MarkSaved();
        Click(new Point(1300, 32)); Pump();
        w.KeyPressQwerty(PhysicalKey.Escape, RawInputModifiers.None); Pump();
        if (generate)
        {
            if (Environment.GetCommandLineArgs().Contains("--audio-check"))
            {
                var player = new Player();
                try
                {
                    session.Cursor = 28 * song.Bar;
                    Wait(w.Cache.Freeze(session, 8, 512, CancellationToken.None));
                    player.Start(session, false, true);
                    var until = DateTime.UtcNow.AddSeconds(15);
                    while (player.Playing && session.Cursor < 28 * song.Bar + 480 && DateTime.UtcNow < until) { Thread.Sleep(25); player.Tick(session); }
                    Check(player.Playing && player.Peak > 0, "Silent playback: " + player.Error);
                    session.Solo = 8;
                    session.SetMix(8, session.Mix(8) with { Level = 0 });
                    player.Update(session, false);
                    Thread.Sleep(450); player.Tick(session);
                    Check(player.Peak == 0 && player.Playing, "Live mixer: " + player.Error);
                    session.Solo = -1;
                    session.SetMix(8, session.Mix(8) with { Level = 85, Instrument = "pluck", Low = -3, Mid = 2, High = 1, Compression = 38 });
                    player.Update(session, false);
                    Thread.Sleep(500); player.Tick(session);
                    Check(player.Peak > 0 && player.Playing, "Live unmute: " + player.Error);
                    if (vst)
                    {
                        session.Solo = 8;
                        session.Rack(8)[1].Values["gain"] = 0; player.Update(session, false);
                        Thread.Sleep(500); player.Tick(session);
                        Check(player.Peak == 0 && player.Playing, "Live VST gain: " + player.Error);
                        session.Rack(8)[1].Bypass = true; player.Update(session, false);
                        Thread.Sleep(400); player.Tick(session);
                        Check(player.Playing && player.Peak > 0, "Live VST bypass: " + player.Error);
                        session.Solo = -1;
                        session.Rack(8).Clear(); session.StoreRack(8);
                    }
                    File.WriteAllText(Path.Combine(dir, "audio.txt"), $"Tick {session.Cursor}, peak {player.Peak}, underruns {player.Underruns}");
                }
                finally { player.Stop(); }
            }
            Wait(w.Generate(true));
            Check(!track.Notes.SequenceEqual(saved), "Regenerate");
            for (int i = 0; i < song.Tracks.Count; i++) if (i != session.Index) Check(song.Tracks[i].Notes.SequenceEqual(before[i]), "Regeneration touched another part");
            session.History(true);
            Check(track.Notes.SequenceEqual(saved), "Undo regeneration");
            session.SetMix(8, new(76, 24, 30, "keys", Low: -2, Mid: 1, High: 4, Compression: 50));
            var mixFile = Path.Combine(dir, "mix.bard");
            session.Song.Save(mixFile);
            Check(Song.Load(mixFile).StudioMix[8] == session.Mix(8), "Mixer persistence");
            var audio = Path.Combine(dir, "mix-" + Guid.NewGuid() + ".wav");
            Wait(w.RenderAudio(true, audio));
            Check(File.Exists(audio) && new FileInfo(audio).Length > 100000, "WAV export");
            File.Move(audio, Path.Combine(dir, "mix.wav"), true);
            session.MarkSaved();
            var profileDialog = w.EditStyle(); Pump();
            var style = w.Editor ?? throw new InvalidOperationException("Style editor");
            Wait(style.Analyze([Path.Combine(dir, "edited.mid")])); Pump();
            using (var shot = style.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "style.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            style.Commit(); Pump(); Wait(profileDialog);
            Check(StyleLibrary.Load(w.styleFile).Current is { Data.Files: 1, Data.Encoder.Code.Length: 12, Phrase: 70, Interaction: 70, Climax: 70 }, "Style library");
            File.Delete(w.styleFile);
            var composerTask = w.EditComposer(); Pump();
            var composer = w.ComposerEditor ?? throw new InvalidOperationException("Composer dialog");
            composer.Memory.Value = 80; composer.Sliders[0].Value = 85; composer.Sliders[1].Value = 45; composer.Sliders[2].Value = 60; Pump();
            using (var shot = composer.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "composer.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            composer.Commit(); Pump(); Wait(composerTask);
            Check(ComposerSettings.Read(w.ComposerFile).Levels.SequenceEqual(new[] { 85, 45, 60, 70 }), "Save composer levels");
            Check(ComposerSettings.Read(w.ComposerFile).Memory == 80, "Save memory strength");
            File.Delete(w.ComposerFile);
            var dialogTask = w.Conversation(); Pump();
            var chat = w.Chat ?? throw new InvalidOperationException("Composer chat");
            Check(AssistantNet.Classify("Раскачай грув") == 6 && AssistantNet.Classify("Дай мелодии дышать") == 1, "Intent network");
            Wait(chat.Ask("Что улучшить")); Pump();
            Check(chat.Target != null, "Assistant analysis");
            chat.Send("В куплете меньше баса, а в дропе чаще бочка");
            chat.Send("Добавь контрмелодию");
            chat.Send("Быстрее на 5"); Wait(chat.Ask("Найди паузы")); Pump();
            Check(chat.Current.Intent["Drop"][5] > 0 && chat.Current.Intent["Verse"][8] < 0, "Draft scope");
            using (var shot = chat.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "dialog.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            var editFinding = chat.OpenFinding(); Pump();
            Check(w.ActivePilot != null && w.ActivePilot.request.Text == "Заполни пустые такты", "Review handoff");
            w.ActivePilot!.Close(false); Wait(editFinding); Pump();
            Check(chat.Current.Intent["Verse"][8] < 0, "Draft survives Copilot");
            chat.Commit(false); Wait(dialogTask); Pump();
            Check(w.ComposerArguments([]).Contains("--intent"), "Dialog accepted");
            var input = w.GetVisualDescendants().OfType<TextBox>().First(t => t.AcceptsReturn);
            input.Text = "Драм-н-бейс в фа-диез миноре, 174 BPM, 64 такта, свинг 56%, сид 31";
            Click(new Point(145, 800));
            var started = DateTime.UtcNow;
            while (session.Song == song && (DateTime.UtcNow - started).TotalSeconds < 40) { Thread.Sleep(50); Pump(); }
            Check(session.Song != song && session.Song.Bpm == 174 && session.Song.End == 64 * 1920 && session.Song.Tracks.Count == 12, "Generate");
            session.Song.Save(Path.Combine(dir, "generated.bard"));
            using var image = w.CaptureRenderedFrame()!;
            image.Save(Path.Combine(dir, "generated.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());

            var hooks = Song.Load(Path.Combine(dir, "generated.bard")).HookComposer;
            Check(hooks is { Candidates.Length: 4, Transfers.Length: > 0 } && hooks.Candidates[hooks.Winner - 1].Total == hooks.Candidates.Max(c => c.Total), "Hook winner");
            var hookTask = w.HookDialog(); Pump();
            var hookWindow = w.OwnedWindows.Single();
            using (var shot = hookWindow.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "hooks23.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            if (Environment.GetCommandLineArgs().Contains("--audio-check"))
            {
                var preview = MainWindow.HookPreview(hooks!.Candidates[0], session.Song.Tempo);
                var audioTest = new Player();
                try
                {
                    audioTest.Start(preview, false, true);
                    for (int j = 0; j < 300 && audioTest.Peak == 0; j++) { Thread.Sleep(30); Pump(); }
                    Check(audioTest.Peak > 0, "Hook preview " + audioTest.Error);
                }
                finally { audioTest.Stop(); }
            }
            hookWindow.Close(); Wait(hookTask);
            var ha = hooks!.Candidates[0].Notes; var hb = hooks.Candidates[1].Notes;
            Check(w.RecordHook("dnb", ha, hb, 1) == 1 && w.RecordHook("dnb", hb, ha, 1) == 1, "Pair replaces vote");
            Check(w.RecordHook("dnb", ha, hb, 0) == 0 && w.RecordHook("dnb", ha, hb, 1) == 1, "Remove vote");
            var learning = w.LearnHooks(); Pump(); var learningWindow = w.OwnedWindows.Single();
            using (var shot = learningWindow.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "learn23.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            learningWindow.Close(); Wait(learning);
            var oldVersion = w.versions.Current!;
            Wait(w.Generate(choice: new(new Recipe(3, 174, 6, 0, 64, 201, 75, 60), hb, true)));
            Check(session.Song.HookComposer is { Manual: true, Examples: 1, Winner: 1 } && w.versions.Current?.Parent == oldVersion.Id && w.HookVotes().Count == 2, "Rebuild and vote");
            var origin = (session.Song.HookComposer!.Bar - 1) * 1920;
            var actual = session.Song.Tracks[8].Notes.Where(n => n.Start >= origin && n.Start < origin + 7680).ToList();
            Check(actual.Count == hb.Length && actual.Zip(hb).All(pair => pair.First.Start == origin + pair.Second[0] * 120 && pair.First.Pitch == pair.Second[1] && pair.First.End - pair.First.Start == pair.Second[2] * 120 - 16), "Exact hook after humanization");
            w.Restore(oldVersion); Pump();
            Check(session.CanArrange, "Standard arrangement");
            session.Choose(3, 0);
            var hits = session.Part.Notes.Take(16).ToArray();
            session.Replace(hits, hits.Select(n => n with { Velocity = 35 }).ToArray());
            session.SetMix(3, new(72, 12, 4, "drums", Low: -6, Mid: -2, High: 4, Compression: 48));
            session.SetMix(6, new(77, 6, 2, "bell"));
            session.Choose(5, 0);
            session.SetMix(5, new(62, 21, 8, "sub", [new("hidden.vst3", "Synth", true, true, new() { { "gain", .55 } })]));
            session.SetCurve("pan", [new(0, 15), new(7680, -35)]);
            session.Split(1);
            session.Song.Pinned.UnionWith([1, 5, 8]);
            var pinTest = session.Song;
            var mixDialog = w.ProductionDialog(); Pump(); var mixPanel = w.OwnedWindows.Single();
            using (var shot = mixPanel.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "production25.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            mixPanel.Close(); Wait(mixDialog);
            session.LearnMix(new(1, 100, new()), 3, [3, 5], MainWindow.ProductionFile);
            var prod = ProductionProfile.Read(MainWindow.ProductionFile);
            Check(!session.MixChanges(3).Any() && session.MixChanges(6).Any() && prod.Styles["dnb"][3].Seen.All(x => x == 1), "Selective learning");
            Check(prod.Styles["dnb"][3].Predict(pinTest, 3, new(), 100) == (session.Mix(3) with { Instrument = "auto" }), "Exact mix");
            Check(prod.Styles["dnb"][3].Predict(pinTest, 3, new(), 0) == new ChannelMix(), "Zero influence");
            prod.Save(Path.Combine(dir, "demo.bardmix"));
            session.SetMix(5, session.Mix(5) with { Low = 4, Compression = 45 });
            var history = Enumerable.Range(0, 1100).ToDictionary(i => i.ToString(), i => i);
            LearningWindow.Put(history, "1", 77);
            var recent = LearningWindow.Recent(history, Path.Combine(dir, "missing-list"));
            Check(recent.Count == 1024 && recent.Last().Key == "1" && !recent.ContainsKey("2"), "Bounded feedback");
            var ui = w.ArrangementDialog(); Pump(); var panel = w.OwnedWindows.Single();
            using (var shot = panel.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "arrange24.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            panel.Close(); Wait(ui);
            var learned = w.LearnArrangement("dnb", [3, 6], 100, true);
            Check(learned.Examples.Count > 0 && learned.Sounds.Count == 2 && learned.Forms.Count == 1 && session.ArrangementChanges("dnb").Count == 0, "Learn selected tracks");
            learned.Save(Path.Combine(dir, "learned.bardarr"));
            Check(ArrangementProfile.Read(Path.Combine(dir, "learned.bardarr")).Examples.Count == learned.Examples.Count, "Profile round trip");
            pinTest.Save(Path.Combine(dir, "pinned.bard"));
            Wait(w.Generate(rebuild: new Recipe(3, 132, 6, 0, 96, 203, 85, 62))); Pump();
            Check(pinTest != session.Song && session.Song.Pinned.SetEquals([1, 5, 8]) && session.Song.Bpm == 174 && session.Length == 64, "Pinned rebuild");
            foreach (int id in pinTest.Pinned) Check(System.Text.Json.JsonSerializer.Serialize(pinTest.Tracks[id]) == System.Text.Json.JsonSerializer.Serialize(session.Song.Tracks[id]), "Pinned track " + id);
            Check(session.Mix(5).Level == 62 && !session.Rack(5).Single().Connected && session.Mix(6).Instrument == "bell" && session.Song.Markers().SequenceEqual(pinTest.Markers()), "Pinned mix and learned sound");
            Check(session.Mix(3).Low < 0 && session.Mix(3).High > 0 && session.Mix(3).Compression > 30 && session.Mix(5).Low == 4 && session.Mix(5).Compression == 45, "Generated production mix");
            session.Song.Save(Path.Combine(dir, "rebuilt.bard"));
            w.Restore(oldVersion); Pump();
            var untouched = session.Song;
            var directorTask = w.OpenDirector(); Pump();
            var director = w.Director ?? throw new InvalidOperationException("Director window");
            director.Silent = true;
            Wait(director.Run()); Pump();
            var shortlist = director.Result ?? throw new InvalidOperationException(director.Status);
            Check(shortlist.Candidates.Length == 4 && shortlist.Finalists.Length == 3 && shortlist.Finalists.All(x => x.Final.Total >= x.Before.Total), "Director scores");
            Check(shortlist.RatingsUsed == 0 && shortlist.Finalists.All(x => x.Final.Neural.Vector.Length == 24), "Neural scores");
            director.Rate(2); director.Rate(5); Pump();
            Check(director.Votes.Read().Single().Value.Stars == 5, "Replace rating");
            using (var shot = director.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "director.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            director.Width = 818; director.Height = 585; Pump();
            if (Environment.GetCommandLineArgs().Contains("--audio-check"))
            {
                var compareTask = director.ComparePairs(); Pump();
                var ab = director.Comparison ?? throw new InvalidOperationException(director.Status);
                ab.Vote(1); Check(director.Pairs.Read().Count == 0, "No choice before audition");
                foreach (int side in new[] { 0, 1 })
                {
                    ab.Play(side);
                    for (int j = 0; j < 300 && (ab.Peak == 0 || side == 1 && !ab.Ready); j++) { Thread.Sleep(30); Pump(); ab.Tick(); }
                    Thread.Sleep(180); ab.Tick(); Pump();
                    Check(ab.Peak > 0, "A/B audio");
                }
                Check(ab.Ready, "A/B listened");
                using (var shot = ab.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "pair.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
                ab.Vote(0); Check(director.Pairs.Read().Single().Value.Choice == 0, "Tie");
                ab.Vote(null); Check(director.Pairs.Read().Count == 0, "Remove pair");
                ab.Vote(1); ab.Vote(-1); Pump();
                Check(Math.Abs(director.Pairs.Read().Single().Value.Choice) == 1, "Replace pair");
                using (var shot = ab.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "pair-result.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
                ab.Move(1); Check(!ab.Ready, "New pair"); ab.Close(); Wait(compareTask);
                var historyTask = director.ShowHistory(); Pump();
                using (var shot = director.History!.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "preferences.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
                director.History!.Close(); Wait(historyTask);
            }
            Wait(director.Run()); Pump();
            Check(director.Result?.PairsUsed == director.Pairs.Read().Count, "Pair history " + director.Status);
            Check(director.Result?.RatingsUsed == 1 && director.Result.Finalists.Any(x => x.Final.Neural.Adjustment != 0), "Personal ranking " + director.Status);
            director.Rate(3); director.Rate(3); Pump();
            Check(director.Votes.Read().Count == 1, "Remove rating");
            using (var shot = director.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, "director-small.png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            using (var report = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(director.Folder, "rank-1", "arrangement.json"))))
            {
                var memory = report.RootElement.GetProperty("musical_memory");
                Check(memory.GetProperty("strength").GetInt32() == 80 && memory.GetProperty("events").EnumerateArray().Any(e => e.GetProperty("neural").GetBoolean()), "Neural memory");
                var personalization = report.RootElement.GetProperty("personal_composer");
                Check(personalization.GetProperty("active").GetBoolean() && personalization.GetProperty("levels")[0].GetInt32() == 85, "Composer active in director");
            }
            File.Delete(director.Pairs.FileName);
            File.Delete(director.Votes.FileName);
            int winner = 0;
            if (Environment.GetCommandLineArgs().Contains("--audio-check"))
            {
                winner = 1; director.Listen(winner);
                for (int j = 0; j < 250 && director.Peak == 0; j++) { Thread.Sleep(30); Pump(); director.Poll(); }
                Check(director.Peak > 0, "Director audio " + director.Status);
            }
            Check(session.Song == untouched && !session.Dirty, "Preview changed project");
            director.Accept(); Wait(directorTask); Pump();
            Check(session.Song != untouched && session.Song.Tracks[8].Notes.SequenceEqual(Song.Load(Path.Combine(director.Folder, $"rank-{winner + 1}", "track.bard")).Tracks[8].Notes), "Director selection");
            // A four-bar MIDI sketch with notes drawn into an empty track.
            var original = Song.Blank();
            var sketch = original with { Tracks = original.Tracks.Select(t => t with { End = 4 * original.Bar }).ToList() };
            for (int i = 0; i < 8; i++) sketch.Tracks[1].Notes.Add(new Tone(i * 960, i * 960 + (i % 2 == 1 ? 760 : 480), 60 + (i * 5) % 9, 80 + i, 0));
            var mid = Path.Combine(dir, "sketch.mid");
            Midi.Save(sketch, mid);
            Wait(w.Import(mid));
            Check(session.Length == 4 && session.Part.Notes.Count == 8, "MIDI import");
            Check(MainWindow.EditedHook(session).Length == 8, "Capture manual melody");
            Wait(w.ContinueClip(4));
            Check(session.Length == 8 && session.Part.Notes.Count > 8 && session.Part.Notes.Take(8).SequenceEqual(sketch.Tracks[1].Notes), "Continue sketch");
            session.History(true); Check(session.Length == 4, "Undo continuation");
            session.History(false);
            var src = session.ReadClip(0);
            session.Place(src, 8, 0);
            Check(session.ReadClip(0).Notes.Length == 0 && session.ReadClip(8).Notes.SequenceEqual(src.Notes), "Clip move");
            session.History(true);
            var wav = Path.Combine(dir, "pulse.wav");
            using (var writer = new BinaryWriter(File.Create(wav)))
            {
                writer.Write("RIFF"u8); writer.Write(44100 + 36); writer.Write("WAVEfmt "u8);
                writer.Write(16); writer.Write((short)1); writer.Write((short)1); writer.Write(44100); writer.Write(88200);
                writer.Write((short)2); writer.Write((short)16); writer.Write("data"u8); writer.Write(44100);
                for (int i = 0; i < 22050; i++) writer.Write((short)(17000 * Math.Sin(i * .037) * Math.Exp(-i * .00013)));
            }
            Wait(w.Sample(wav));
            Check(session.Mix(1).Sample?.Pcm.Length > 40000, "Sample");
            session.SetCurve("echo", [new(0, 5), new(7680, 65), new(15360, 10)]);
            string output = Path.Combine(dir, "sketch.bard");
            session.Song.Save(output);
            Check(Song.Load(output).Tracks[1].Curves["echo"].Length == 3 && Song.Load(output).StudioMix[1].Sample != null, "Curve and sample roundtrip");
            string mix = Path.Combine(dir, "sketch.wav");
            Wait(w.RenderAudio(true, mix));
            Check(File.ReadAllBytes(mix).Skip(44).Any(b => b != 0), "Sampler WAV");
            var beforeRecognition = session.Song;
            Wait(w.Transcribe(wav, 1, 129, 75));
            Check(session.Song != beforeRecognition && session.Song.Bpm == 129 && session.Song.Tracks[1].Notes.Count > 0, "Audio to MIDI");
            Click(new Point(158, 93)); Capture("sampler"); session.MarkSaved();
        }
        Check(MainWindow.Route("Улучши переход") == 4 && MainWindow.Route("Измени бас") == 2 && MainWindow.Route("Сравни аранжировки") == 3 && MainWindow.Route("Хочу техно") == 1, "Hub routing");
        w.Load(Path.Combine(dir, "moved.bard"), "Trap 42");
        w.SetView(0);
        var lead = session.Song.Tracks[8].Notes.First(n => n.Start >= session.Song.Bar * 40);
        session.Choose(10, lead.Start);
        w.piano.Layers.Add(8);
        Check(w.piano.SelectLayer(lead.Pitch, lead.Start) && session.Index == 8 && session.Selected == lead && w.piano.Layers.Contains(10), "Switch layer");
        w.Arrange(new(Right: true, Reversed: true, Locked: true, Width: 325, Profile: "eco"));
        session.Top = lead.Pitch + 3; w.piano.Layers.UnionWith([6, 7, 9]); w.SetView(0);
        Capture("layers20");
        Check(Backend.Cpu == "eco" && File.Exists(Path.Combine(MainWindow.UserHome, "workspace.json")), "Layout");
        w.Arrange(new LayoutOptions());
        w.SnapshotNow("Первая версия", true);
        var root = w.versions.Current!;
        w.SnapshotNow("Вариант A", true);
        w.Restore(root);
        w.SnapshotNow("Вариант B", true);
        Check(w.versions.List().Count(x => x.Parent == root.Id) == 2, "Branching");
        void Inspect(Task task, string image)
        {
            Pump();
            var window = w.OwnedWindows.Single();
            using (var shot = window.CaptureRenderedFrame()!) shot.Save(Path.Combine(dir, image + ".png"), new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            window.Close(); Wait(task);
        }
        Check(MainWindow.ThemeMatches(session.Part, session.Song.Bar).Count > 1, "Theme matches");
        Inspect(w.ThemeMap(), "memory21");
        Inspect(w.AssistantHub(), "assistant20");
        Inspect(w.ModelDialog(), "models20");
        Inspect(w.VersionDialog(), "versions20");
        File.WriteAllText(Path.Combine(dir, "result.txt"), generate ? "Generated and edited" : "Edited");
    }
}

