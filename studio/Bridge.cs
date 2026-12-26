namespace BardStudio;

internal static class Bridge
{
    public static string Publish(Song song, string root)
    {
        string id = Guid.NewGuid().ToString("N");
        string folder = Path.Combine(root, id);
        Directory.CreateDirectory(folder);
        void Export(string file, int? index = null)
        {
            Midi.Save(song, file, index);
            using var stream = new BinaryWriter(File.Create(Path.ChangeExtension(file, ".seq")));
            stream.Write(1); stream.Write(song.Ppq);
            for (int j = 1; j < song.Tracks.Count; j++)
            {
                if (index.HasValue && j != index.Value) continue;
                foreach (var note in song.Tracks[j].Notes)
                {
                    stream.Write(note.Start); stream.Write(note.End);
                    stream.Write((byte)note.Pitch); stream.Write((byte)note.Velocity); stream.Write((byte)note.Channel);
                }
            }
        }
        Export(Path.Combine(folder, $"00 - All - {song.Bpm} BPM.mid"));
        for (int i = 1; i < song.Tracks.Count; i++)
        {
            var part = song.Tracks[i];
            if (part.Notes.Count == 0) continue;
            var name = new string(part.Name.Where(c => char.IsLetterOrDigit(c) || c == ' ' || c == '-').Take(48).ToArray());
            Export(Path.Combine(folder, $"{i:00} - {name}.mid"), i);
        }
        // Publish only complete snapshots. Earlier snapshots stay valid during drag and drop.
        string pointer = Path.Combine(root, id + ".tmp");
        File.WriteAllText(pointer, id);
        File.Move(pointer, Path.Combine(root, "current.txt"), true);
        return folder;
    }
}
