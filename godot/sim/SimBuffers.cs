// Mémoire GPU de la simulation : mêmes champs que les tenseurs de alife/sim/world.py (AGENT_KEYS), en tableaux de taille fixe.
// Disposition std430 : que des scalaires de 4 octets, donc aucun bourrage entre C# et GLSL (à garder ainsi).
using System;
using System.Runtime.InteropServices;
using Godot;

namespace ALife.Sim;

[StructLayout(LayoutKind.Sequential)]
public struct Creature                      // 72 octets ; doit suivre `struct Creature` de sim_step.glsl champ pour champ
{
    public float X, Y, Ang, Z, Energy, Hp, Water, Age;
    public float Diet, Fur, Size, Wing;     // gènes
    public uint Color;                      // RGB8 empaqueté
    public uint Flags;                      // bit 0 vivant, 1 œuf, 2 dinosaure
    public int Owner, Species, FleeUntil;
    public float FleeAng;
}

[StructLayout(LayoutKind.Sequential)]
public struct Cell                          // 32 octets, une par case de la grille WW×WH
{
    public float Food, Meat, Dry, Fire, Temp, Alt, Fert;
    public uint Biome;
}

[StructLayout(LayoutKind.Sequential)]
public struct Counters                      // remis à zéro à chaque pas ; seule donnée relue chaque image
{
    public uint Alive, Births, Deaths, Pad;
}

public sealed class SimBuffers : IDisposable
{
    public const int NIn = 20, NHid = 16, NOut = 3;                         // config.py : N_IN, N_HID, N_OUT
    public const int BrainFloats = NIn * NHid + NHid * NHid + NHid * NOut + NHid;   // W1, Wr, W2, hid = 640 (2,5 Ko)

    public readonly RenderingDevice Rd;
    public readonly int N, WW, WH;
    public Rid Creatures, Brains, Grid, Count;

    public SimBuffers(RenderingDevice rd, int n, int ww, int wh)
    {
        Rd = rd; N = n; WW = ww; WH = wh;
        Creatures = Upload(new Creature[n]);
        Brains = Upload(new float[(long)n * BrainFloats]);                 // 140 000 créatures : 358 Mo
        Grid = Upload(new Cell[ww * wh]);
        Count = Upload(new Counters[1]);
    }

    // shortcut: monde vide ; le chargement d'un état exporté de Python (alife_save.pt) viendra avec la parité de jeu
    public Rid Upload<T>(T[] data) where T : struct
    {
        byte[] bytes = MemoryMarshal.AsBytes(data.AsSpan()).ToArray();
        return Rd.StorageBufferCreate((uint)bytes.Length, bytes);
    }

    public void Write<T>(Rid buffer, T[] data, uint offset = 0) where T : struct
    {
        byte[] bytes = MemoryMarshal.AsBytes(data.AsSpan()).ToArray();
        Rd.BufferUpdate(buffer, offset, (uint)bytes.Length, bytes);
    }

    public Counters ReadCounters() => MemoryMarshal.Read<Counters>(Rd.BufferGetData(Count, 0, 16));

    public Godot.Collections.Array<RDUniform> Uniforms()
    {
        var set = new Godot.Collections.Array<RDUniform>();
        Rid[] order = { Creatures, Brains, Grid, Count };                  // bindings 0..3 de sim_step.glsl
        for (int b = 0; b < order.Length; b++)
        {
            var u = new RDUniform { UniformType = RenderingDevice.UniformType.StorageBuffer, Binding = b };
            u.AddId(order[b]);
            set.Add(u);
        }
        return set;
    }

    public void Dispose()
    {
        foreach (var rid in new[] { Creatures, Brains, Grid, Count })
            Rd.FreeRid(rid);
    }
}
