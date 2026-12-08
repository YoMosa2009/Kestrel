namespace Kestrel.Engine;

/// <summary>Streaming state of one block instance. GLA blocks carry an (H, D, D) recurrent
/// matrix plus the last k-1 conv inputs; attention blocks carry a KV cache.</summary>
public sealed class BlockState
{
    public float[]? S;       // GLA: heads * hd * hd
    public float[]? Conv;    // GLA: (k-1) * d, oldest row first
    public float[]? K, V;    // attention: capacity * kvHeads * hd
    public int Len;          // attention: cached positions
    public float[]? CanonA, CanonM;   // V4 Canon conv caches: (k-1) * d each

    /// <summary>Grow the KV arrays to hold at least <paramref name="positions"/> positions.</summary>
    internal void EnsureKv(int positions, int kvRow, int maxPositions)
    {
        if (K!.Length >= positions * kvRow) return;
        int cap = Math.Min(maxPositions, Math.Max(positions, 2 * (K.Length / kvRow)));
        var k = new float[cap * kvRow]; var v = new float[cap * kvRow];
        Array.Copy(K, k, Len * kvRow); Array.Copy(V!, v, Len * kvRow);
        K = k; V = v;
    }

    internal BlockState CloneShallowKv() => new()
    {
        S = (float[]?)S?.Clone(), Conv = (float[]?)Conv?.Clone(), K = K, V = V, Len = Len,
        CanonA = (float[]?)CanonA?.Clone(), CanonM = (float[]?)CanonM?.Clone(),
    };
}

/// <summary>Everything the model has absorbed so far in one conversation. Because GLA
/// state is O(1) per block and the attention KV cache is bounded by the context, the
/// whole thing is a few MB and can be saved to disk and restored exactly — a session
/// resumes where it left off, with no re-reading of the transcript.</summary>
public sealed class InferenceState
{
    public const int FormatVersion = 2;     // v2: V4 Canon caches (v1 files load when Canon is off)

    public int Loops { get; }
    public int Position { get; internal set; }
    public List<int> Tokens { get; } = new();

    internal readonly BlockState[] Entry, Exit;
    internal readonly BlockState[,] Core;    // [loop, core block]

    internal InferenceState(KestrelConfig c, int loops)
    {
        if (loops < 1 || loops > c.RMax)
            throw new ArgumentOutOfRangeException(nameof(loops), $"loops must be 1..{c.RMax}");
        Loops = loops;
        Entry = Make(c, c.NEntry, 0);
        Exit = Make(c, c.NExit, c.NEntry + c.NCore);
        Core = new BlockState[loops, c.NCore];
        for (int r = 0; r < loops; r++)
            for (int i = 0; i < c.NCore; i++) Core[r, i] = New(c, c.NEntry + i);
    }

    InferenceState(InferenceState src)
    {
        Loops = src.Loops;
        Position = src.Position;
        Tokens.AddRange(src.Tokens);
        Entry = src.Entry.Select(b => b.CloneShallowKv()).ToArray();
        Exit = src.Exit.Select(b => b.CloneShallowKv()).ToArray();
        Core = new BlockState[src.Core.GetLength(0), src.Core.GetLength(1)];
        for (int r = 0; r < Core.GetLength(0); r++)
            for (int i = 0; i < Core.GetLength(1); i++) Core[r, i] = src.Core[r, i].CloneShallowKv();
    }

    /// <summary>A cheap rewind point (copies GLA state, shares the append-only KV arrays).
    /// Valid to <see cref="Restore"/> into the state it was taken from.</summary>
    public InferenceState Snapshot() => new(this);

    public void Restore(InferenceState snap)
    {
        if (snap.Loops != Loops) throw new InvalidOperationException("snapshot has a different loop count");
        Position = snap.Position;
        Tokens.Clear(); Tokens.AddRange(snap.Tokens);
        for (int i = 0; i < Entry.Length; i++) Copy(snap.Entry[i], Entry[i]);
        for (int i = 0; i < Exit.Length; i++) Copy(snap.Exit[i], Exit[i]);
        for (int r = 0; r < Loops; r++)
            for (int i = 0; i < Core.GetLength(1); i++) Copy(snap.Core[r, i], Core[r, i]);

        static void Copy(BlockState from, BlockState to)
        {
            from.S?.CopyTo(to.S!, 0);
            from.Conv?.CopyTo(to.Conv!, 0);
            from.CanonA?.CopyTo(to.CanonA!, 0);
            from.CanonM?.CopyTo(to.CanonM!, 0);
            to.Len = from.Len;
        }
    }

    internal IEnumerable<BlockState> All()
    {
        foreach (var b in Entry) yield return b;
        foreach (var b in Core) yield return b;
        foreach (var b in Exit) yield return b;
    }

    static BlockState[] Make(KestrelConfig c, int n, int first) =>
        Enumerable.Range(0, n).Select(i => New(c, first + i)).ToArray();

    static BlockState New(KestrelConfig c, int index)
    {
        int canon = (c.CanonKernel - 1) * c.DModel;
        if (c.IsAttention(index))
        {
            // KV grows on demand (V4 contexts reach 32k: ~370 MB of cache at R=4 if preallocated)
            int kv = Math.Min(c.ContextLength, 2048) * c.NKvHeads * c.HeadDim;
            return new BlockState
            {
                K = new float[kv], V = new float[kv],
                CanonA = c.Canon ? new float[canon] : null, CanonM = c.Canon ? new float[canon] : null,
            };
        }
        return new BlockState
        {
            S = new float[c.NHeads * c.HeadDim * c.HeadDim],
            Conv = new float[(c.ConvKernel - 1) * c.DModel],
            CanonM = c.Canon ? new float[canon] : null,
        };
    }

    // ------------------------------------------------------------------ persistence

    static int[] Fingerprint(KestrelConfig c) => new[]
    {
        c.VocabSize, c.DModel, c.NHeads, c.NKvHeads, c.HeadDim, c.NEntry, c.NCore, c.NExit,
        c.ConvKernel, c.ContextLength, c.AttnEvery,
        c.Canon ? 1 : 0, c.LoopGate ? 1 : 0, c.AttnRope ? 1 : 0, c.ValueResidual ? 1 : 0,
    };

    public void Save(Stream s, KestrelConfig c)
    {
        using var w = new BinaryWriter(s, System.Text.Encoding.UTF8, leaveOpen: true);
        w.Write("KSES"u8);
        w.Write(FormatVersion);
        foreach (int f in Fingerprint(c)) w.Write(f);
        w.Write(Loops);
        w.Write(Position);
        w.Write(Tokens.Count);
        foreach (int t in Tokens) w.Write(t);
        int kvRow = c.NKvHeads * c.HeadDim;
        foreach (var b in All())
        {
            if (b.S != null) { WriteFloats(w, b.S); WriteFloats(w, b.Conv!); }
            else
            {
                w.Write(b.Len);
                WriteFloats(w, b.K!.AsSpan(0, b.Len * kvRow));
                WriteFloats(w, b.V!.AsSpan(0, b.Len * kvRow));
            }
            if (b.CanonA != null) WriteFloats(w, b.CanonA);
            if (b.CanonM != null) WriteFloats(w, b.CanonM);
        }
    }

    public static InferenceState Load(Stream s, KestrelConfig c)
    {
        using var r = new BinaryReader(s, System.Text.Encoding.UTF8, leaveOpen: true);
        if (!r.ReadBytes(4).AsSpan().SequenceEqual("KSES"u8))
            throw new InvalidDataException("not a Kestrel session file");
        int ver = r.ReadInt32();
        if (ver != FormatVersion && !(ver == 1 && !c.Canon && !c.LoopGate && c.AttnRope && !c.ValueResidual))
            throw new InvalidDataException($"session format v{ver} not supported");
        var fp = Fingerprint(c);
        if (ver == 1) fp = fp[..^4];             // v1 files carry the 11 V3 entries only
        foreach (int f in fp)
            if (r.ReadInt32() != f)
                throw new InvalidDataException("this session was saved by a different model");
        var st = new InferenceState(c, r.ReadInt32()) { Position = r.ReadInt32() };
        int n = r.ReadInt32();
        for (int i = 0; i < n; i++) st.Tokens.Add(r.ReadInt32());
        int kvRow = c.NKvHeads * c.HeadDim;
        foreach (var b in st.All())
        {
            if (b.S != null) { ReadFloats(r, b.S); ReadFloats(r, b.Conv!); }
            else
            {
                b.Len = r.ReadInt32();
                b.EnsureKv(b.Len, kvRow, c.ContextLength);
                ReadFloats(r, b.K.AsSpan(0, b.Len * kvRow));
                ReadFloats(r, b.V.AsSpan(0, b.Len * kvRow));
            }
            if (b.CanonA != null) ReadFloats(r, b.CanonA);
            if (b.CanonM != null) ReadFloats(r, b.CanonM);
        }
        return st;
    }

    static void WriteFloats(BinaryWriter w, ReadOnlySpan<float> a) =>
        w.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(a));

    static void ReadFloats(BinaryReader r, Span<float> a) =>
        r.BaseStream.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(a));
}
